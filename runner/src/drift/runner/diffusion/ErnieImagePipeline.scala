package drift.runner.diffusion

import drift.runner.lora.{LoraFiles, LoraReport}
import drift.runner.models.*
import drift.runner.models.Flux2.Grid
import drift.runner.ops.{Ops, TensorScope}
import drift.runner.tensor.*
import drift.runner.text.*

import java.awt.image.BufferedImage
import java.nio.file.Path
import java.util.SplittableRandom

/** ERNIE-Image end to end (diffusers' `ErnieImagePipeline`, without its prompt
  * enhancer), the Turbo or the full checkpoint, which their weights do not tell
  * apart: the prompt as typed after `<s>`, through Ministral 3 3B to the
  * residual stream before its last layer; noise in packed 2 × 2 patches of the
  * FLUX.2 VAE's 32 channels, denoised by Euler steps on `linspace(1, 0, steps +
  * 1)` shifted by 4 at every size, with CFG when asked; the latents decoded by
  * the FLUX.2 VAE. img2img: the init image's latents mixed with the noise at
  * the schedule's step `steps − ⌊steps × strength⌋`, the steps from there run,
  * under a mask when one comes.
  */
final class ErnieImagePipeline(
    ops: Ops,
    diffusionModel: Path,
    vae: Path,
    textEncoder: Path,
    tokenizerFile: Option[Path]
) extends ImagePipeline {

  // the products' activations in BF16, as the reference runs: they pass F16's
  // range (sd-cpp's flash attention overflows on this model)
  ops.wideProducts = true
  private val transformer = ErnieImage.open(ops, diffusionModel)

  def family: String = "ERNIE-Image"

  /** Turbo's; the full checkpoint wants 50, at CFG 4 to 5. */
  override def defaultSteps: Int = 8
  def takesInitImage: Boolean = true
  override def takesMask: Boolean = true
  def takesReferences: Boolean = false
  def takesLoras: Boolean = true
  override def ownShift: Boolean = true
  override def takesSigmas: Boolean = true
  def takesGuidance: Boolean = false

  private val encoder = Mistral.open(ops, textEncoder)

  /** The text encoder's own vocabulary, in a GGUF or in ComfyUI's safetensors,
    * unless a `tokenizer.json` is given for one that holds none.
    */
  private val tokenizer: Tokenizer =
    if (textEncoder.getFileName.toString.endsWith(".gguf"))
      GgufTokenizer.of(textEncoder)
    else
      tokenizerFile
        .map(TokenizerJson.load)
        .orElse(TekkenTokenizer.embedded(textEncoder))
        .getOrElse(
          throw new IllegalArgumentException(
            s"${textEncoder.getFileName} holds no tokenizer: pass --tokenizer <ERNIE-Image's tokenizer.json>"
          )
        )
  private val autoencoder = FluxVae.open(ops, vae)
  private val loraFiles = new LoraFiles(ops)
  private val projection = LatentProjection.named(
    LatentProjection.Flux2,
    transformer.config.latentChannels
  )

  /** The tokenizer's `model_max_length`. */
  private val MaximumTextTokens = 2048
  private val Shift = 4.0

  require(
    encoder.config.hidden == transformer.config.textWidth,
    s"the transformer takes ${transformer.config.textWidth} text features, " +
      s"not ${encoder.config.hidden}: is the text encoder Ministral 3 3B?"
  )

  /** The prompt's text for every step, `[L, hidden]`; an empty prompt is `<s>`
    * alone.
    */
  private def text(prompt: String): Tensor = {
    val ids =
      tokenizer.encode(prompt, addSpecial = true).take(MaximumTextTokens)
    val features =
      ops.allocate(DType.F32, Shape.of(ids.length, encoder.config.hidden))
    val out =
      ops.allocate(DType.F32, Shape.of(ids.length, transformer.config.hidden))
    try {
      encoder.encode(ids, Seq(encoder.config.layers - 1), features)
      transformer.embedText(features, out)
      out
    } catch {
      case error: Throwable =>
        ops.release(out)
        throw error
    } finally ops.release(features)
  }

  /** `image`'s packed latents. */
  private def latents(image: BufferedImage): Tensor = {
    val pixels = ops.fromFloats(
      Shape.of(image.getHeight, image.getWidth, 3),
      Images.pixels(image)
    )
    try autoencoder.encode(pixels)
    finally ops.release(pixels)
  }

  def generate(
      request: ImageRequest,
      progress: (Int, Int) => Unit
  ): BufferedImage = {
    require(
      request.width % 16 == 0 && request.height % 16 == 0,
      s"${request.width} × ${request.height}: ERNIE-Image takes multiples of 16"
    )
    val (loras, problems) = loraFiles.open(request.loras)
    LoraReport.print(loras, problems, transformer.useLoras(loras))
    val grid = Grid(request.height / 16, request.width / 16)
    val features = transformer.config.latentChannels
    val guided = request.cfgScale != 1f
    val held = new TensorScope(ops)
    try {
      val conditional = held.keep(text(request.prompt))
      val unconditional =
        Option.when(guided)(held.keep(text(request.negativePrompt)))
      // a request's own levels (a turbo LoRA's) in place of the schedule
      val sigmas = request.sigmas.getOrElse(
        FlowSchedule.shifted(
          (0 to request.steps)
            .map(i => 1f - i.toFloat / request.steps),
          // `shifted` takes its logarithm
          math.log(request.shift.getOrElse(Shift))
        )
      )
      val random = new SplittableRandom(request.seed)
      val noise = Array.fill(grid.tokens * features)(Noise.gaussian(random))
      val x = held.fromFloats(Shape.of(grid.tokens, features), noise)
      val inpainting =
        request.mask.filter(_ => request.initImage.isDefined).map { mask =>
          new Inpainting(
            ops,
            x.shape,
            Inpainting.weights(mask, grid.height, grid.width, features),
            noise
          )
        }
      // img2img: x = σ × noise + (1 − σ) × init at the first step run
      val first = request.initImage.fold(0) { init =>
        val start = FlowSchedule.firstStep(request.steps, request.strength)
        val encoded =
          latents(Images.resized(init, request.width, request.height))
        try {
          FlowSampler.started(ops, x, encoded, sigmas(start), inpainting)
        } finally ops.release(encoded)
        start
      }
      FlowSampler.run(
        ops,
        x,
        sigmas,
        first,
        request.steps,
        velocityAt = (i, into) =>
          transformer.velocity(
            x,
            grid,
            conditional,
            sigmas(i),
            into
          ),
        guidance = unconditional.map(uncond =>
          FlowSampler.Guidance(
            request.cfgScale,
            (i, into) =>
              transformer.velocity(
                x,
                grid,
                uncond,
                sigmas(i),
                into
              )
          )
        ),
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
                  grid.height,
                  grid.width
                )
            )
          ),
        progress = progress
      )
      inpainting.foreach(_.release())
      Images.decoding("the image")
      val rgb = autoencoder.decode(x, grid.height)
      try Images.toImage(ops.toFloats(rgb), request.width, request.height)
      finally ops.release(rgb)
    } finally held.close()
  }

  def close(): Unit = {
    loraFiles.close()
    autoencoder.close()
    transformer.close()
    encoder.close()
  }
}
