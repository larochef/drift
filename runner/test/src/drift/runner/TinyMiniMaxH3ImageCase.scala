package drift.runner

import drift.runner.models.{
  MiniMaxH3,
  MiniMaxH3ConditionRows,
  MiniMaxH3Layout,
  MiniMaxH3Reference,
  MiniMaxH3Vae,
  MiniMaxH3VideoEncoder,
  Posterior
}
import drift.runner.formats.SafetensorsModel
import drift.runner.ops.Ops
import drift.runner.tensor.{DType, Shape, TorchRandom}

/** The golden tiny MiniMax-H3-Image (`fixtures/tiny_minimax_h3_image.py`) on a
  * backend: the transformer's velocity over the `[text | reference | picture]`
  * layout the runner builds, through the base head and its step's offset; the
  * image VAE's decoder in tiles and its encoder, against diffusers'.
  */
object TinyMiniMaxH3ImageCase {

  private val Folder = "tiny/minimax_h3_image"

  private def layout(golden: SafetensorsModel) = {
    val Seq(text, referenceHeight, referenceWidth, height, width) =
      golden("shape").decode().map(_.toInt).toSeq
    val tags = golden("tags").decode().map(_.toInt)
    val visionRows = tags.indices
      .filter(i => tags(i) == 0 && (i == 0 || tags(i - 1) != 0))
      .map(start =>
        (start, tags.indices.drop(start).takeWhile(tags(_) == 0).size)
      )
    MiniMaxH3Layout(
      textTokens = text,
      frames = 1,
      latentHeight = height,
      latentWidth = width,
      audioLatents = 0,
      visionRows = visionRows,
      references =
        Seq(MiniMaxH3Reference.Image(referenceHeight, referenceWidth))
    )
  }

  /** The largest difference between the runner's (t, h, w) of each row and
    * diffusers' layout's.
    */
  def layoutError(): Double =
    Fixtures.withSafetensors(s"$Folder/expected.safetensors") { golden =>
      val expected = golden("positions").decode()
      val actual = layout(golden).positions
      expected.indices.map(i => math.abs(actual(i) - expected(i))).max
    }

  /** The picture's velocity at step 3, relative to its largest magnitude. */
  def velocityError(ops: Ops): Double = {
    val model = MiniMaxH3.open(ops, Fixtures.path(s"$Folder/model.safetensors"))
    try
      Fixtures.withSafetensors(s"$Folder/expected.safetensors") { golden =>
        val c = model.config
        assert(
          c.audioWidth.isEmpty && c.outputHeads == 6,
          s"audio ${c.audioWidth}, ${c.outputHeads} heads"
        )
        val laid = layout(golden)
        val encoded = ops.fromFloats(
          Shape.of(laid.textTokens, c.textWidth),
          golden("text").decode()
        )
        val text = ops.allocate(DType.F32, Shape.of(laid.textTokens, c.hidden))
        model.encodeText(encoded, text)
        val reference = golden("reference_rows").decode()
        val references = Seq(
          MiniMaxH3ConditionRows(
            Some(
              ops.fromFloats(
                Shape.of(reference.length / c.videoWidth, c.videoWidth),
                reference
              )
            ),
            None
          )
        )
        val rows = ops.fromFloats(
          Shape.of(laid.videoRows, c.videoWidth),
          golden("picture_rows").decode()
        )
        val out = ops.allocate(DType.F32, rows.shape)
        val Seq(sigma, next) = golden("sigmas").decode().toSeq
        model.pictureVelocity(laid, text, rows, sigma, next, out, references)
        relativeError(ops.toFloats(out), golden("velocity").decode())
      }
    finally model.close()
  }

  /** The decoded picture's worst error (in [0, 1]), four tiles blended. */
  def decodedError(ops: Ops): Double = {
    val decoder = MiniMaxH3Vae.open(
      ops,
      Fixtures.path(s"$Folder" + "_vae/model.safetensors"),
      tilePixels = 64,
      tileOverlap = 16
    )
    try
      Fixtures.withSafetensors(s"$Folder" + "_vae/expected.safetensors") {
        golden =>
          assert(decoder.Frames == 1, s"${decoder.Frames} frames a token")
          val decoded =
            decoder.decodePicture(golden("latents").decode(), 6, 7)
          val expected = golden("decoded").decode()
          expected.indices.map(i => math.abs(decoded(i) - expected(i))).max
      }
    finally decoder.close()
  }

  /** The encoder's errors, relative to the largest latent: the mean, and a draw
    * off a generator of seed 7 (rounded to F16).
    */
  def encodedErrors(ops: Ops): Seq[Double] = {
    val encoder = MiniMaxH3VideoEncoder.open(
      ops,
      Fixtures.path(s"$Folder" + "_vae/model.safetensors"),
      tilePixels = 64,
      tileOverlap = 16,
      groups = 8
    )
    try
      Fixtures.withSafetensors(s"$Folder" + "_vae/expected.safetensors") {
        golden =>
          val picture = Seq(golden("picture").decode())
          Seq(
            relativeError(
              encoder.encode(picture, 96, 112, Posterior.Mean),
              golden("mean").decode()
            ),
            relativeError(
              encoder.encode(
                picture,
                96,
                112,
                Posterior.Drawn(new TorchRandom(7))
              ),
              golden("drawn").decode()
            )
          )
      }
    finally encoder.close()
  }

  private def relativeError(
      actual: Array[Float],
      expected: Array[Float]
  ): Double = TinyMiniMaxH3Case.relativeError(actual, expected)
}
