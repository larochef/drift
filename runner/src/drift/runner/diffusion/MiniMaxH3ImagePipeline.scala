package drift.runner.diffusion

import drift.runner.lora.{LoraFiles, LoraReport}
import drift.runner.models.*
import drift.runner.ops.{Ops, TensorScope}
import drift.runner.tensor.*
import drift.runner.text.{Tokenizer, TokenizerJson}
import drift.runner.vision.ImageSizing

import java.awt.image.BufferedImage
import java.nio.file.Path

/** MiniMax-H3-Image end to end (diffusers' `MiniMaxH3ImageModularPipeline`,
  * `text2image` and `image_conditioned`): MiniMax H3's transformer without its
  * audio layers, one latent frame, through the image VAE.
  *   - The canvas: the request's sides as multiples of 32, scaled up at its
  *     aspect to at least 4 megapixels when smaller (diffusers'
  *     `min_generation_area`) — the model's working range — and the picture
  *     resized back to the request with LANCZOS.
  *   - The presentation: each reference's label `"Picture i: "` and its vision
  *     block (the image at a 1024 short edge, through Qwen3-VL's tower in the
  *     text encoder's file or `vision`), then the prompt bare, through
  *     Qwen3-VL-32B to the residual stream after its 50th layer, projected and
  *     refined once by the transformer; a vision block's rows modulated as the
  *     picture's.
  *   - References (up to 16, each its own size, its short edge brought within
  *     1024 and 2048): encoded by the image VAE as a posterior draw rounded to
  *     F16, packed `[text | references | picture]` each one slot on the rotary
  *     clock, mixed with noise at `t = 0.999` and held there.
  *   - Noise from torch's CPU generator of the request's seed, in diffusers'
  *     order: the references' posterior draws, the picture's latents, the
  *     references' noise.
  *   - Steps down the six distilled levels (`MiniMaxH3Config.PddSigmas`), one
  *     forward a step, each through the output head of its step; another step
  *     count spreads its levels over the same curve, custom sigmas run as
  *     given, the heads blended by the levels they span. A step re-noises
  *     (`lcm`, fresh noise off the same generator after the others' draws): the
  *     released pipeline's Euler (`euler`) reproduces its pictures, but leaves
  *     small faces, teeth and hands malformed and the texture harsh. The
  *     checkpoint is guidance-distilled: no negative prompt, no CFG, no flow
  *     shift.
  *   - img2img (and a mask) as the other flow models run it: the init image's
  *     latents (the posterior's mean) mixed in at the first step run.
  *   - The latents decoded whole by the image VAE's 2-D ViT in its released
  *     256-pixel tiles.
  */
final class MiniMaxH3ImagePipeline(
    ops: Ops,
    diffusionModel: Path,
    vae: Path,
    textEncoder: Path,
    tokenizerFile: Path,
    vision: Option[Path]
) extends ImagePipeline {

  def family: String = "MiniMax-H3-Image"
  override def defaultSteps: Int = MiniMaxH3Config.PddSigmas.size - 1
  def takesInitImage: Boolean = true
  override def takesMask: Boolean = true
  def takesReferences: Boolean = true
  def takesLoras: Boolean = true
  override def ownShift: Boolean = true
  override def takesSigmas: Boolean = true
  def takesGuidance: Boolean = false
  override def samplers: Seq[String] = MiniMaxH3ImagePipeline.Samplers
  override def defaultSampler: String = MiniMaxH3ImagePipeline.Lcm

  // the quantized products' activations pass F16's range
  ops.wideProducts = true
  private val tokenizer: Tokenizer = TokenizerJson.load(tokenizerFile)
  private val encoder = Qwen3.open(ops, textEncoder)
  private val transformer = MiniMaxH3.open(ops, diffusionModel)
  private val decoder = MiniMaxH3Vae.open(ops, vae)
  require(
    decoder.Frames == 1,
    s"${vae.getFileName} is MiniMax H3's video VAE: MiniMax-H3-Image takes its image VAE"
  )
  private val loraFiles = new LoraFiles(ops)

  // the encoder and the vision tower, opened by the first request needing them
  private var imageEncoderOpened = Option.empty[MiniMaxH3VideoEncoder]
  private var towerOpened = Option.empty[QwenVision]
  private def imageEncoder = imageEncoderOpened.getOrElse {
    val opened = MiniMaxH3VideoEncoder.open(ops, vae)
    imageEncoderOpened = Some(opened)
    opened
  }
  private def tower = towerOpened.getOrElse {
    // an mmproj when one is given, else the tower the text encoder carries
    val opened = vision.fold(
      QwenVision.fromWeights(ops, textEncoder, "visual.")
    )(QwenVision.open(ops, _))
    towerOpened = Some(opened)
    opened
  }

  private val c = transformer.config
  private val channels = c.videoWidth / 4
  private val TextLayer = 50
  private val LatentScale = 16
  private val projection =
    LatentProjection.named(LatentProjection.MiniMaxH3, c.videoWidth)

  /** The image sizing of the tower (Qwen3-VL's image processor's bounds). */
  private def sizing =
    ImageSizing(tower.config.patch, tower.config.merge, 65536, 16777216)

  /** The prompt's text for every step, `[L, hidden]`, after `pieces`; and the
    * vision blocks' rows.
    */
  private def text(
      prompt: String,
      pieces: Seq[MiniMaxH3Piece]
  ): (Tensor, Seq[(Int, Int)]) = {
    val (presentation, visionRows) =
      MiniMaxH3Pipeline.presentation(tokenizer, pieces, prompt)
    val encoded = MiniMaxH3Pipeline.encoded(
      ops,
      encoder,
      if (presentation.images.isEmpty) None else Some(tower),
      presentation,
      TextLayer
    )
    try {
      val out = ops.allocate(
        DType.F32,
        Shape.of(presentation.ids.length.toLong, c.hidden.toLong)
      )
      transformer.encodeText(encoded, out)
      (out, visionRows)
    } finally ops.release(encoded)
  }

  /** `image`'s normalized latents `[h, w, C]` (its sides multiples of 16) by
    * `posterior`.
    */
  private def latents(image: BufferedImage, posterior: Posterior) =
    imageEncoder.encode(
      Seq(Images.pixels(image)),
      image.getHeight,
      image.getWidth,
      posterior
    )

  def generate(
      request: ImageRequest,
      progress: (Int, Int) => Unit
  ): BufferedImage = {
    require(
      request.references.size <= MiniMaxH3ImagePipeline.MaximumReferences,
      s"MiniMax-H3-Image takes at most ${MiniMaxH3ImagePipeline.MaximumReferences} references, not ${request.references.size}"
    )
    if (request.cfgScale != 1f)
      println(
        s"[WARN] MiniMax-H3-Image is guidance-distilled and runs no negative prompt: CFG ${request.cfgScale} taken as 1"
      )
    val (width, height) =
      MiniMaxH3ImagePipeline.canvas(request.width, request.height)
    if ((width, height) != (request.width, request.height))
      println(
        s"generating on a $width × $height canvas, resized to ${request.width} × ${request.height} (MiniMax-H3-Image works from 4 megapixels)"
      )
    val (latentHeight, latentWidth) =
      (height / LatentScale, width / LatentScale)
    val (loras, problems) = loraFiles.open(request.loras)
    LoraReport.print(loras, problems, transformer.useLoras(loras))
    val random = new TorchRandom(request.seed)
    val held = new TensorScope(ops)
    try {
      // the references: their posterior draws come first off the generator
      val referenced = request.references.zipWithIndex.map { (image, i) =>
        val forVae = MiniMaxH3ImagePipeline.boundedShortEdge(image, 1024, 2048)
        val forTower =
          MiniMaxH3ImagePipeline.boundedShortEdge(image, 1024, 1024)
        // cropped at the top left to whole latents; the latents to whole
        // patches after the draw, as diffusers crops them
        val (cropWidth, cropHeight) = (
          forVae.getWidth / LatentScale * LatentScale,
          forVae.getHeight / LatentScale * LatentScale
        )
        val cropped =
          if (cropWidth == forVae.getWidth && cropHeight == forVae.getHeight)
            forVae
          else forVae.getSubimage(0, 0, cropWidth, cropHeight)
        (forTower, cropped, i)
      }
      if (referenced.nonEmpty) {
        println(
          s"reading ${referenced.size} references: ${referenced.map((_, image, _) => s"${image.getWidth} × ${image.getHeight}").mkString(", ")} (VAE)"
        )
        imageEncoder.onTile = Images.countBar(
          referenced
            .map((_, image, _) =>
              imageEncoder.tiles(1, image.getHeight, image.getWidth)
            )
            .sum,
          "tiles/s"
        )
      }
      val referenceLatents =
        try
          referenced.map { (_, image, _) =>
            val (height, width) =
              (image.getHeight / LatentScale, image.getWidth / LatentScale)
            val drawn = latents(image, Posterior.Drawn(random))
            val (kept, keptWidth) = (height / 2 * 2, width / 2 * 2)
            MiniMaxH3Conditions.Latents(
              Array.tabulate(kept * keptWidth * channels) { i =>
                val (y, x, c) = (
                  i / (keptWidth * channels),
                  i / channels % keptWidth,
                  i % channels
                )
                drawn((y * width + x) * channels + c)
              },
              1,
              kept,
              keptWidth
            )
          }
        finally imageEncoder.onTile = () => ()
      val pieces = referenced.flatMap { (image, _, i) =>
        Seq(
          MiniMaxH3Piece.Label(s"Picture ${i + 1}: "),
          MiniMaxH3Piece.Vision(
            sizing.prepare(image, s"reference $i"),
            MiniMaxH3References.ImagePad
          )
        )
      }
      val (prompt, visionRows) = text(request.prompt, pieces)
      held.keep(prompt)
      // the picture's noise, then each reference's, mixed at its level
      def drawnNoise() = MiniMaxH3Conditions.patchify(
        MiniMaxH3Conditions.channelsLast(
          random.normal(latentHeight * latentWidth * channels),
          1,
          latentHeight,
          latentWidth,
          channels
        ),
        1,
        latentHeight,
        latentWidth,
        channels
      )
      val noise = drawnNoise()
      val references = referenceLatents.map { latents =>
        val (h, w) = (latents.height, latents.width)
        val drawn = MiniMaxH3Conditions.channelsLast(
          random.normal(latents.values.length),
          1,
          h,
          w,
          channels
        )
        val rows = MiniMaxH3Conditions.patchify(
          MiniMaxH3Conditions.mixed(
            latents.values,
            drawn,
            MiniMaxH3Config.VideoConditionTime
          ),
          1,
          h,
          w,
          channels
        )
        MiniMaxH3ConditionRows(
          Some(
            held.fromFloats(
              Shape.of(rows.length / c.videoWidth, c.videoWidth),
              rows
            )
          ),
          None
        )
      }
      val layout = MiniMaxH3Layout(
        textTokens = prompt.shape.dimensions.head.toInt,
        frames = 1,
        latentHeight = latentHeight,
        latentWidth = latentWidth,
        audioLatents = 0,
        visionRows = visionRows,
        references = referenceLatents.map(latents =>
          MiniMaxH3Reference.Image(latents.height, latents.width)
        )
      )
      val sigmas = request.sigmas
        .getOrElse(MiniMaxH3ImagePipeline.levels(request.steps))
        // as the released sampler steps: each level through its F32 timestep
        .map(sigma => 1f - (1f - sigma))
      val steps = sigmas.size - 1
      val x = held.fromFloats(Shape.of(layout.videoRows, c.videoWidth), noise)
      val (gridHeight, gridWidth) = (latentHeight / 2, latentWidth / 2)
      val inpainting =
        request.mask.filter(_ => request.initImage.isDefined).map { mask =>
          new Inpainting(
            ops,
            x.shape,
            Inpainting.weights(
              Images.resized(mask, width, height),
              gridHeight,
              gridWidth,
              c.videoWidth
            ),
            noise
          )
        }
      val first = request.initImage.fold(0) { init =>
        val start = FlowSchedule.firstStep(steps, request.strength)
        val values = MiniMaxH3Conditions.patchify(
          latents(Images.resized(init, width, height), Posterior.Mean),
          1,
          latentHeight,
          latentWidth,
          channels
        )
        val encoded = ops.fromFloats(x.shape, values)
        try FlowSampler.started(ops, x, encoded, sigmas(start), inpainting)
        finally ops.release(encoded)
        start
      }
      FlowSampler.run(
        ops,
        x,
        sigmas,
        first,
        steps,
        velocityAt = (i, into) => {
          transformer.pictureVelocity(
            layout,
            prompt,
            x,
            sigmas(i),
            sigmas(i + 1),
            into,
            references
          )
          // H3's velocity points towards the data, the sampler's away from it
          ops.scale(into, -1f, into)
        },
        guidance = None,
        inpainting = inpainting,
        onVelocity = (step, steps, velocity, sigma) =>
          projection.foreach(drawn =>
            preview(
              step,
              steps,
              () =>
                drawn.estimate(
                  ops.toFloats(x),
                  ops.toFloats(velocity),
                  sigma,
                  gridHeight,
                  gridWidth
                )
            )
          ),
        progress = progress,
        move = Option.when(
          request.sampler.getOrElse(
            defaultSampler
          ) == MiniMaxH3ImagePipeline.Lcm
        )(
          FlowSampler.renoising(
            ops,
            sigmas,
            _ => drawnNoise()
          )
        )
      )
      inpainting.foreach(_.release())
      val decoded = MiniMaxH3Conditions.unpatchify(
        ops.toFloats(x),
        1,
        latentHeight,
        latentWidth,
        channels
      )
      Images.decoding("the image")
      val tiles = decoder.pictureTiles(latentHeight, latentWidth)
      val bar = Images.decodeBar()
      var done = 0
      decoder.onTile = () => {
        done += 1
        bar(done.toDouble / tiles)
      }
      val rgb =
        try decoder.decodePicture(decoded, latentHeight, latentWidth)
        finally decoder.onTile = () => ()
      // quantized to 8 bits by truncation, as the released pipeline does
      val picture = Images.toImage(
        rgb.map(value => math.floor(value * 255f).toFloat / 255f * 2 - 1),
        width,
        height
      )
      MiniMaxH3References.lanczos(picture, request.width, request.height)
    } finally held.close()
  }

  def close(): Unit = {
    loraFiles.close()
    towerOpened.foreach(_.close())
    imageEncoderOpened.foreach(_.close())
    decoder.close()
    transformer.close()
    encoder.close()
  }
}

object MiniMaxH3ImagePipeline {

  val Euler = "euler"

  /** Re-noising (`FlowSampler.renoising`), a request's without one. */
  val Lcm = "lcm"

  /** The samplers a request may name. */
  val Samplers: Seq[String] = Seq(Lcm, Euler)

  /** The released checkpoint's limit. */
  val MaximumReferences = 16

  /** diffusers' `min_generation_area`: the pixels a canvas has at least. */
  val MinimumArea: Int = 2048 * 2048
  val Multiple = 32

  /** The canvas a `width` × `height` picture is generated on (diffusers'
    * `get_image_canvas_size`): both sides scaled by `√(MinimumArea / area)`
    * when the area is smaller, each rounded to the nearest multiple of 32.
    */
  def canvas(width: Int, height: Int): (Int, Int) = {
    val scale =
      math.max(1.0, math.sqrt(MinimumArea.toDouble / (width.toLong * height)))
    def rounded(side: Int) =
      math.max(Multiple, math.rint(side * scale / Multiple).toInt * Multiple)
    (rounded(width), rounded(height))
  }

  /** `image` with its short edge brought within `[minimum, maximum]`
    * (diffusers' `bound_short_edge`): kept when it is, else scaled at its
    * aspect onto the nearer bound, its sides rounded to multiples of 32,
    * through LANCZOS.
    */
  def boundedShortEdge(
      image: BufferedImage,
      minimum: Int,
      maximum: Int
  ): BufferedImage = {
    val (width, height) = (image.getWidth, image.getHeight)
    require(
      math.min(width, height) >= Multiple,
      s"a reference needs at least $Multiple pixels a side, not $width × $height"
    )
    val short = math.min(width, height)
    if (short >= minimum && short <= maximum) image
    else {
      val scale = (if (short < minimum) minimum else maximum).toDouble / short
      def rounded(side: Int) =
        math.max(Multiple, math.rint(side * scale / Multiple).toInt * Multiple)
      MiniMaxH3References.lanczos(image, rounded(width), rounded(height))
    }
  }

  /** The levels of `steps` steps: the distilled six for six, else `steps` equal
    * parts of the same curve (linear between its levels), then 0.
    */
  def levels(steps: Int): IndexedSeq[Float] = {
    require(steps >= 1, s"$steps steps")
    val grid = MiniMaxH3Config.PddSigmas
    val distilled = grid.size - 1
    if (steps == distilled) grid
    else
      (0 to steps).map { i =>
        val position = i.toDouble * distilled / steps
        val below = math.min(position.toInt, distilled - 1)
        val fraction = position - below
        (grid(below) + (grid(below + 1) - grid(below)) * fraction).toFloat
      }
  }
}
