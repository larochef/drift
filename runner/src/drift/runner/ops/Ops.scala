package drift.runner.ops

import drift.runner.tensor.*

/** The operations blocks and models are written against (`specs/42`). Two
  * backends implement them: `CpuOps`, the slow and obviously correct reference,
  * and `HipOps`, the kernels. The same model code runs on both, which is how
  * the kernels are tested.
  *
  * Tensors belong to the backend that allocated them, or are registered
  * mappings both can read. `out` arguments are written, never read, and may be
  * the same tensor as an input for elementwise operations. Activations are F32;
  * weights may be any storage type.
  */
trait Ops
    extends AutoCloseable
    with MemoryOps
    with ElementwiseOps
    with NormalisationOps
    with LinearOps
    with ExpertsOps
    with AttentionOps
    with ConvolutionOps
    with LayoutOps
    with SequenceOps {

  def name: String

  /** Called as the backend is given each piece of work (a kernel launched): a
    * step's are counted to say how far a later one has got. The server's to set
    * around a generation.
    */
  var onWork: () => Unit = () => ()

  /** `linear`, its result also added to the residual streams (`streamsCombine`
    * into `into.residual` with `into.writes`). One launch where the backend
    * fuses them.
    */
  def linearIntoStreams(
      x: Tensor,
      weight: Tensor,
      out: Tensor,
      into: StreamsWrite
  ): Unit = {
    linear(x, weight, out)
    streamsCombine(into.residual, out, into.writes)
  }

  /** `moeCombine` (no residual), its result also added to the residual streams
    * as `linearIntoStreams` adds it.
    */
  def moeCombineIntoStreams(
      expertOut: Tensor,
      weights: Tensor,
      shared: Option[SharedExpert],
      out: Tensor,
      into: StreamsWrite
  ): Unit = {
    moeCombine(expertOut, weights, shared, None, out)
    streamsCombine(into.residual, out, into.writes)
  }

  /** The whole mixture of experts on `x`, its sum into `out` and into the
    * residual streams: `expertOutputs`, then `moeCombineIntoStreams` with the
    * shared expert gated over `x`. One launch past the routing where the
    * backend fuses it.
    */
  def mixtureIntoStreams(
      x: Tensor,
      weights: ExpertProjections,
      into: ExpertActivations,
      out: Tensor,
      streams: StreamsWrite
  ): Unit = {
    expertOutputs(x, weights, into)
    moeCombineIntoStreams(
      into.expertOut,
      into.routeWeights,
      Some(SharedExpert(into.sharedOut, x, weights.sharedRouter)),
      out,
      streams
    )
  }

  /** A copy of `weight` cheaper to read, for products whose results only guide
    * (an MTP head's drafts, which verification checks), or `weight` itself. The
    * copy is the caller's to release when it is not `weight`.
    */
  def draftWeight(weight: Tensor): Tensor = weight

  /** Whether hyper-connections of this shape (`streams` of `width`, a low rank
    * of `lowRank`) run faster with Q8_0 products, the type the backend fuses
    * them in.
    */
  def fusesHyperConnectionsInQ8(
      streams: Int,
      width: Long,
      lowRank: Long
  ): Boolean = false

  /** A hyper-connection's read of the residual streams `x` (`[tokens, streams ×
    * width]`): each stream RMS-normed with `norm` (plus `weightOffset`) into
    * `normed`, the low-rank gate `gates = up · silu(down · normed / streams)`,
    * then `out = mean_j sigmoid(gates_j) ⊙ normed_j` (`[tokens, width]`); and
    * with `inject`, the write weights' logits `writes = inject · normed`. `low`
    * and `gates` are scratch. Two launches where the backend fuses them.
    */
  def hyperConnection(
      x: Tensor,
      norm: Tensor,
      epsilon: Float,
      weightOffset: Float,
      streams: Int,
      down: Tensor,
      up: Tensor,
      inject: Option[(Tensor, Tensor)],
      normed: Tensor,
      low: Tensor,
      gates: Tensor,
      out: Tensor
  ): Unit = {
    groupRmsNorm(x, norm, streams, epsilon, weightOffset, normed)
    linear(normed, down, low)
    scaledActivation(Activation.Silu, 1f / streams, low, low)
    linear(low, up, gates)
    streamsMix(gates, normed, streams, out)
    inject.foreach((weight, writes) => linear(normed, weight, writes))
  }
}

/** Where a block's output joins residual streams: `residual` `[tokens, streams
  * × width]` gains `2 sigmoid(writes[t, j] / streams)` times it in each stream
  * (`writes` `[tokens, streams]`).
  */
final case class StreamsWrite(residual: Tensor, writes: Tensor)

/** The shape and dtype rules both backends enforce, so a mistake fails the same
  * way on either.
  */
object Ops
    extends CommonChecks
    with MemoryChecks
    with ElementwiseChecks
    with NormalisationChecks
    with LinearChecks
    with ExpertsChecks
    with AttentionChecks
    with ConvolutionChecks
    with LayoutChecks
    with SequenceChecks

/** The rules several groups of operations share.
  */
private[ops] trait CommonChecks {

  def requireF32(operation: String, tensors: Tensor*): Unit =
    tensors.foreach { tensor =>
      require(
        tensor.dtype == DType.F32,
        s"$operation takes F32, not ${tensor.dtype}"
      )
    }

  def requireSameShape(operation: String, tensors: Tensor*): Unit =
    require(
      tensors.map(_.shape).distinct.size == 1,
      s"$operation needs equal shapes, got ${tensors.map(_.shape).mkString(", ")}"
    )

  /** Same-shape F32 operands. */
  def checkElementwise(operation: String, tensors: Tensor*): Unit = {
    requireF32(operation, tensors*)
    requireSameShape(operation, tensors*)
  }

  /** Returns the row count. */
  def checkRowWise(
      operation: String,
      x: Tensor,
      out: Tensor,
      rowVectors: Tensor*
  ): Long = {
    checkElementwise(operation, x, out)
    require(x.shape.rank >= 1, s"$operation needs at least one dimension")
    rowVectors.foreach { vector =>
      requireF32(operation, vector)
      require(
        vector.shape == Shape.of(x.shape.last),
        s"$operation: ${vector.shape} for rows of ${x.shape.last}"
      )
    }
    x.shape.elementCount / x.shape.last
  }
}
