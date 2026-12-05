package drift.runner

import java.nio.file.Paths

import drift.runner.models.Models
import drift.runner.ops.{HipOps, MatVecInputs}

/** Where a decode step's time goes: the host's submission of the step's kernels
  * against the step's wall time. With a token count, each step is a speculative
  * verification of that many tokens instead (the states kept per token), as MTP
  * drafting runs it.
  *
  * `./mill runner.gpuTest.runMain drift.runner.DecodeProfile <model.gguf> [verified tokens | draft] [context]`
  *
  * `draft` times a chained MTP draft and its argmax instead; a context runs
  * that many tokens first.
  */
object DecodeProfile {
  def main(arguments: Array[String]): Unit = {
    val ops = new HipOps(Gpu.hip, MatVecInputs.Float)
    val model = Models.open(ops, Paths.get(arguments(0)), None)
    // a context first when asked (`DecodeProfile <model> [verified|draft] [context]`)
    val context = arguments.lift(2).fold(32)(_.toInt)
    val sequence = model.newSequence(context + 256, 64)
    sequence.reserve(context + 200)
    Array.range(100, 100 + context).grouped(512).zipWithIndex.foreach {
      (part, index) =>
        ops.toFloats(
          model.forward(part, index * 512, sequence, allLogits = false)
        )
    }
    val drafting = arguments.lift(1).contains("draft")
    lazy val chained = ops.allocate(
      drift.runner.tensor.DType.F32,
      drift.runner.tensor.Shape
        .of(1, model.asInstanceOf[drift.runner.models.Drafting].hiddenSize)
    )
    val verified = arguments.lift(1).filterNot(_ == "draft").map(_.toInt)
    def step(position: Int): (Double, Double) = {
      val start = System.nanoTime()
      if (drafting) {
        // a chained draft: the MTP head on its own last state, then its token
        val head = model.asInstanceOf[drift.runner.models.Drafting]
        ops.copy(
          if (position == context) head.hidden.rows(0, 1) else head.draftHidden,
          chained
        )
        val logits =
          head.draft(Array(1000 + position), chained, position, sequence)
        val submitted = System.nanoTime()
        ops.argmax(logits)
        val done = System.nanoTime()
        return ((submitted - start) / 1e6, (done - start) / 1e6)
      }
      val logits = verified match {
        case Some(count) =>
          model.verify(
            Array.tabulate(count)(i => 1000 + (position + i) % 5000),
            position,
            sequence
          )
        case None =>
          model.forward(
            Array(1000 + position % 5000),
            position,
            sequence,
            allLogits = false
          )
      }
      val submitted = System.nanoTime()
      ops.toFloats(logits)
      val done = System.nanoTime()
      ((submitted - start) / 1e6, (done - start) / 1e6)
    }
    (context until context + 68).foreach(step) // warm-up
    val samples = (context + 68 until context + 128).map(step)
    println(
      f"host submission ${samples.map(_._1).sum / samples.size}%.2f ms, whole step ${samples.map(_._2).sum / samples.size}%.2f ms"
    )
    model.close()
    ops.close()
  }
}
