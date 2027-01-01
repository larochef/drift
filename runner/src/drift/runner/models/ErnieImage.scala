package drift.runner.models

import drift.runner.formats.FormatException
import drift.runner.lora.{Lora, LoraUpdates}
import drift.runner.models.Flux2.Grid
import drift.runner.ops.*
import drift.runner.tensor.*
import drift.runner.weights.WeightSource

import java.nio.file.Path
import scala.collection.mutable

/** ERNIE-Image's diffusion transformer, its sizes read from the weights (8B:
  * 4096 wide, 32 heads of 128, 36 blocks, an MLP of 12288, text features 3072
  * wide, 128 latent features).
  */
final case class ErnieImageConfig(
    hidden: Int,
    heads: Int,
    headDimension: Int,
    layers: Int,
    intermediate: Int,
    textWidth: Int,
    latentChannels: Int,
    timeChannels: Int
)

object ErnieImageConfig {
  val Theta = 256.0
  val Epsilon = 1e-6f

  /** The values of a head each RoPE axis turns: the text's length or place, the
    * row, the column.
    */
  val RopeAxes: Seq[Int] = Seq(32, 48, 48)

  /** Whether the weights are an ERNIE-Image transformer's. */
  def holds(source: WeightSource): Boolean =
    source.has("layers.0.adaLN_sa_ln.weight") &&
      source.has("x_embedder.proj.weight")

  def of(source: WeightSource): ErnieImageConfig = {
    if (!holds(source))
      throw new FormatException(
        "no ERNIE-Image transformer (layers.0.adaLN_sa_ln.weight)"
      )
    def dimensions(name: String) =
      source.shape(name).dimensions.map(_.toInt)
    // a 1 × 1 convolution, `[hidden, channels, 1, 1]`
    val patch = dimensions("x_embedder.proj.weight")
    if (patch.drop(2).exists(_ != 1))
      throw new FormatException(
        s"an ERNIE-Image of ${patch.last} × ${patch.last} patches: only one latent a token is known"
      )
    val hidden = patch(0)
    val headDimension = dimensions("layers.0.self_attention.norm_q.weight").head
    if (headDimension != RopeAxes.sum)
      throw new FormatException(
        s"an ERNIE-Image with heads of $headDimension: only ${RopeAxes.sum} is known"
      )
    ErnieImageConfig(
      hidden = hidden,
      heads = hidden / headDimension,
      headDimension = headDimension,
      layers = Iterator
        .from(0)
        .takeWhile(i => source.has(s"layers.$i.adaLN_sa_ln.weight"))
        .size,
      intermediate = dimensions("layers.0.mlp.gate_proj.weight").head,
      textWidth = dimensions("text_proj.weight").last,
      latentChannels = patch(1),
      timeChannels = dimensions("time_embedding.linear_1.weight").last
    )
  }
}

/** ERNIE-Image's diffusion transformer (diffusers'
  * `ErnieImageTransformer2DModel`), from its original names.
  *   - Tokens: the image's packed latents through `x_embedder` (a 1 × 1
  *     convolution), then the text encoder's features through `text_proj`, once
  *     per prompt (`embedText`).
  *   - Positions on three RoPE axes (theta 256, 32/48/48 values): the image
  *     `(L, y, x)` for `L` text tokens, the text `(l, 0, 0)`. Each of the 64
  *     angles stands twice in a row over the head's values, yet the values
  *     paired are `m` and `m + 64`: the two turn by different angles
  *     (`Ops.ropeValues`), as the model was trained.
  *   - The timestep (σ × 1000, rounded to BF16 as the reference holds it)
  *     through a sinusoid, sines first, and an MLP; from it, after a SiLU, one
  *     modulation for all the blocks (`adaLN_modulation`: shift, scale and gate
  *     for the attention, then for the MLP), and without it the final norm's
  *     scale and shift.
  *   - Every block: an RMS norm modulated, q, k and v (RMS norms on the heads,
  *     then RoPE), attention over [image ; text], a gated residual; then the
  *     MLP's own, a GeGLU (exact GELU). No biases in the blocks.
  *   - The final layer on the image's tokens: a layer norm modulated, a linear.
  */
final class ErnieImage private (ops: Ops, source: WeightSource)
    extends AutoCloseable {

  val config: ErnieImageConfig = ErnieImageConfig.of(source)
  private val c = config
  private val weights = new HybridWeights(ops, source, gguf = true)
  private val epsilon = ErnieImageConfig.Epsilon
  private val width = c.hidden.toLong

  private def floats(name: String, count: Long): Tensor =
    weights.floats(name, name, Shape.of(count))

  /** Every linear's weight, by its name (its LoRA site). */
  private val siteWeights = mutable.Map.empty[String, Tensor]

  /** A linear of the blocks, without a bias. */
  final private class Linear(val site: String) {
    val weight: Tensor = source(s"$site.weight")
    siteWeights(site) = weight
  }

  private def affineLayer(
      site: String,
      outputs: Long,
      weight: Option[Tensor] = None
  ): Affine = {
    val layer = Affine(
      weight.getOrElse(source(s"$site.weight")),
      floats(s"$site.bias", outputs),
      site
    )
    siteWeights(site) = layer.weight
    layer
  }

  final private class Block(prefix: String) {
    private val attention = s"$prefix.self_attention"
    val attentionNorm: Tensor = floats(s"$prefix.adaLN_sa_ln.weight", width)
    val q = new Linear(s"$attention.to_q")
    val k = new Linear(s"$attention.to_k")
    val v = new Linear(s"$attention.to_v")
    val qNorm: Tensor = floats(s"$attention.norm_q.weight", c.headDimension)
    val kNorm: Tensor = floats(s"$attention.norm_k.weight", c.headDimension)
    val out = new Linear(s"$attention.to_out.0")
    val mlpNorm: Tensor = floats(s"$prefix.adaLN_mlp_ln.weight", width)
    val gate = new Linear(s"$prefix.mlp.gate_proj")
    val up = new Linear(s"$prefix.mlp.up_proj")
    val down = new Linear(s"$prefix.mlp.linear_fc2")
  }

  private val blocks = (0 until c.layers).map(i => new Block(s"layers.$i"))
  private val imageIn = affineLayer(
    "x_embedder.proj",
    width,
    Some(source("x_embedder.proj.weight").view(width, c.latentChannels))
  )
  private val textIn = new Linear("text_proj")
  private val timeIn = affineLayer("time_embedding.linear_1", width)
  private val timeOut = affineLayer("time_embedding.linear_2", width)
  private val blockModulation = affineLayer("adaLN_modulation.1", 6 * width)
  private val finalModulation = affineLayer("final_norm.linear", 2 * width)
  private val finalOut = affineLayer("final_linear", c.latentChannels)

  // ---- LoRAs ---------------------------------------------------------------------

  /** The active LoRAs' updates, by site. */
  private val updates = new LoraUpdates(ops)

  /** kohya's names (`lora_unet_layers_0_self_attention_to_q`): the model's with
    * every dot an underscore.
    */
  private val kohyaNames: Map[String, String] =
    siteWeights.keys
      .map(name => s"lora_unet_${name.replace('.', '_')}" -> name)
      .toMap

  /** Makes `loras` (each at its multiplier) the active set, replacing the last;
    * they read the model's own names and kohya's. Returns the targets that
    * matched nothing or a weight of another shape, left unapplied.
    */
  def useLoras(loras: Seq[(Lora, Float)]): Seq[String] = {
    val placed = loras.flatMap((lora, multiplier) =>
      lora.pairs.toSeq.map { (target, pair) =>
        val site = kohyaNames.getOrElse(target, target)
        val fits = siteWeights.get(site).exists { weight =>
          weight.shape.dimensions.head == pair.up.shape.dimensions.head &&
          weight.shape.last == pair.down.shape.last
        }
        (target, site, pair.copy(scale = pair.scale * multiplier), fits)
      }
    )
    updates.use(
      placed
        .collect { case (_, site, pair, true) => site -> pair }
        .groupMap(_._1)(_._2)
    )
    placed.collect { case (target, _, _, false) => target }.distinct
  }

  private def affine(layer: Affine, x: Tensor, out: Tensor): Unit =
    layer(ops, x, out, updates)

  private def linear(layer: Linear, x: Tensor, out: Tensor): Unit = {
    ops.linear(x, layer.weight, out)
    updates(x, layer.site, out)
  }

  /** `layers` of one input. */
  private def linears(x: Tensor, layers: (Linear, Tensor)*): Unit = {
    ops.linears(x, layers.map(_._1.weight), layers.map(_._2))
    layers.foreach((layer, out) => updates(x, layer.site, out))
  }

  // ---- The pass ------------------------------------------------------------------

  private val attention =
    new PlainAttention(ops, c.heads, c.heads, c.headDimension)

  /** Flat buffers for `tokens` rows, grown when too small; each use takes the
    * `prefix` it needs.
    */
  final private class Buffers(val tokens: Int) extends WorkBuffers(ops) {
    private val wide = tokens * width
    private val mlp = tokens.toLong * c.intermediate
    val x: Tensor = flat(DType.F32, wide)
    val normed: Tensor = flat(DType.F32, wide)
    val q: Tensor = flat(DType.F32, wide)
    val k: Tensor = flat(DType.F32, wide)
    val v: Tensor = flat(DType.F32, wide)
    val rotatedQueries: Tensor = flat(DType.F32, wide)
    val rotatedKeys: Tensor = flat(DType.F32, wide)
    val projected: Tensor = flat(DType.F32, wide)
    val mlpGate: Tensor = flat(DType.F32, mlp)
    val mlpUp: Tensor = flat(DType.F32, mlp)
  }

  private val buffers = new GrownBuffers(new Buffers(_))

  /** The RoPE tables of the layouts last asked for (the image's grid, the
    * text's length), the same at every step: a prompt's and its negative's.
    */
  private val tables =
    mutable.LinkedHashMap.empty[(Grid, Int), (Tensor, Tensor)]
  private val KeptTables = 2

  private def releaseTables(layout: (Grid, Int)): Unit =
    tables.remove(layout).foreach { (cosines, sines) =>
      ops.release(cosines)
      ops.release(sines)
    }

  private def tablesFor(grid: Grid, textTokens: Int): (Tensor, Tensor) =
    tables.getOrElse(
      (grid, textTokens), {
        if (tables.size >= KeptTables) releaseTables(tables.head._1)
        val angles = ErnieImage.angles(grid, textTokens)
        val shape =
          Shape.of(grid.tokens + textTokens, c.headDimension)
        val made = (
          ops.fromFloats(shape, angles.map(math.cos(_).toFloat)),
          ops.fromFloats(shape, angles.map(math.sin(_).toFloat))
        )
        tables((grid, textTokens)) = made
        made
      }
    )

  /** The prompt's text for every step: the encoder's features (`[L,
    * textWidth]`) into `out` (`[L, hidden]`).
    */
  def embedText(features: Tensor, out: Tensor): Unit = {
    val tokens = features.shape.dimensions.head
    require(
      features.shape == Shape.of(tokens, c.textWidth) &&
        out.shape == Shape.of(tokens, width),
      s"embedText: features ${features.shape}, out ${out.shape}"
    )
    linear(textIn, features, out)
  }

  /** The velocity at `timestep` (σ in [0, 1]) of `latents` (the image's packed
    * latents on `grid`, `[tokens, latentChannels]` row by row), given the
    * prompt's `text` (`[L, hidden]` from `embedText`), into `out` (like
    * `latents`).
    */
  def velocity(
      latents: Tensor,
      grid: Grid,
      text: Tensor,
      timestep: Float,
      out: Tensor
  ): Unit = {
    val length = text.shape.dimensions.head.toInt
    val tokens = grid.tokens + length
    require(
      latents.shape == Shape.of(grid.tokens, c.latentChannels) &&
        out.shape == latents.shape,
      s"velocity: latents ${latents.shape}, out ${out.shape} on $grid"
    )
    val w = buffers(tokens)
    val small = new TensorScope(ops)
    def vector(elements: Long) =
      small.allocate(DType.F32, Shape.of(1, elements))
    try {
      val embedded = small.fromFloats(
        Shape.of(1, c.timeChannels),
        TimestepSinusoid(
          Bf16.round(timestep * 1000f),
          c.timeChannels / 2,
          sinesFirst = true,
          singleFrequencies = true,
          bf16 = true
        )
      )
      val (inner, time) = (vector(width), vector(width))
      affine(timeIn, embedded, inner)
      ops.activation(Activation.Silu, inner, inner)
      affine(timeOut, inner, time)
      val finalModulated = vector(2 * width)
      affine(finalModulation, time, finalModulated)
      ops.activation(Activation.Silu, time, time)
      val modulation = vector(6 * width)
      affine(blockModulation, time, modulation)
      def part(table: Tensor, i: Int) =
        table.view(table.shape.last / width, width).rows(i, 1).view(width)

      // [image ; text]
      def rows(t: Tensor) = t.prefix(tokens, width)
      val stream = rows(w.x)
      affine(imageIn, latents, stream.rows(0, grid.tokens))
      ops.copy(text, stream.rows(grid.tokens, length))
      val (cosines, sines) = tablesFor(grid, length)
      val (heads, d) = (c.heads.toLong, c.headDimension.toLong)
      def headNorm(x: Tensor, weight: Tensor) = {
        val heading = x.view(tokens * heads, d)
        ops.rmsNorm(heading, weight, epsilon, 0f, heading)
      }
      val (normed, projected) = (rows(w.normed), rows(w.projected))
      val (q, k, v) = (rows(w.q), rows(w.k), rows(w.v))
      val (queries, keys) = (rows(w.rotatedQueries), rows(w.rotatedKeys))
      val (gate, up) = (
        w.mlpGate.prefix(tokens, c.intermediate),
        w.mlpUp.prefix(tokens, c.intermediate)
      )

      /** The stream normed then modulated by the `first` shift and the scale
        * after it, into `normed`.
        */
      def modulated(norm: Tensor, first: Int): Unit = {
        ops.rmsNorm(stream, norm, epsilon, 0f, normed)
        ops.modulate(
          normed,
          part(modulation, first + 1),
          part(modulation, first),
          normed
        )
      }
      blocks.foreach { b =>
        modulated(b.attentionNorm, 0)
        linears(normed, b.q -> q, b.k -> k, b.v -> v)
        headNorm(q, b.qNorm)
        headNorm(k, b.kNorm)
        def turn(x: Tensor, turned: Tensor) =
          ops.ropeValues(
            x.view(tokens, heads, d),
            cosines,
            sines,
            turned.view(tokens, heads, d)
          )
        turn(q, queries)
        turn(k, keys)
        // the attention's output into `normed`, no longer read
        attention(queries, keys, v, normed)
        linear(b.out, normed, projected)
        ops.gatedAdd(stream, projected, part(modulation, 2))
        modulated(b.mlpNorm, 3)
        linears(normed, b.gate -> gate, b.up -> up)
        ops.gated(Activation.GeluErf, gate, up, gate)
        linear(b.down, gate, projected)
        ops.gatedAdd(stream, projected, part(modulation, 5))
      }

      // the final layer on the image's tokens: rows (scale ; shift)
      val last = normed.rows(0, grid.tokens)
      ops.layerNorm(stream.rows(0, grid.tokens), None, None, epsilon, last)
      ops.modulate(last, part(finalModulated, 0), part(finalModulated, 1), last)
      affine(finalOut, last, out)
    } finally small.close()
  }

  def close(): Unit = {
    updates.close()
    tables.keys.toSeq.foreach(releaseTables)
    attention.close()
    buffers.release()
    weights.release()
    source.close()
  }
}

object ErnieImage {

  /** Each token's angle per value of a head, `[tokens, 128]`: the image's, row
    * by row, then the text's; per axis `position × theta^(−2j / axis)`, each
    * twice in a row.
    */
  private[models] def angles(grid: Grid, textTokens: Int): Array[Double] = {
    val frequencies = ErnieImageConfig.RopeAxes.map(axis =>
      Array.tabulate(axis / 2)(j =>
        math.pow(ErnieImageConfig.Theta, -2.0 * j / axis)
      )
    )
    def token(positions: Int*): Array[Double] =
      positions.toArray
        .zip(frequencies)
        .flatMap((position, axis) =>
          axis.flatMap { frequency =>
            val angle = position * frequency
            Array(angle, angle)
          }
        )
    val image = Array
      .tabulate(grid.tokens)(i =>
        token(textTokens, i / grid.width, i % grid.width)
      )
    val text = Array.tabulate(textTokens)(token(_, 0, 0))
    (image ++ text).flatten
  }

  def open(ops: Ops, path: Path): ErnieImage = {
    val source = WeightSource.open(ops, path)
    try new ErnieImage(ops, source)
    catch {
      case error: Throwable =>
        source.close()
        throw error
    }
  }
}
