package drift.runner

import utest.*

import drift.runner.ops.{CpuOps, HipOps, MatVecInputs, Ops}
import drift.runner.tensor.{Comparison, DType, Shape, Tolerance}

/** Qwen Sparse Attention's kernels against the `Cpu` backend at Qwen 4's sizes:
  * the choice of blocks over thousands of them (the radix select, and its ties:
  * blocks whose every head scores below zero score exactly 0), the attention
  * over chosen blocks for a decode step, a verification and a prefill chunk,
  * and the pooling of keys into blocks.
  */
object SparseAttentionTests extends TestSuite {

  private def bothBackends[A](run: Ops => A)(compare: (A, A) => Unit): Unit = {
    val cpu = new CpuOps
    val hip = new HipOps(Gpu.hip, MatVecInputs.Float)
    try compare(run(cpu), run(hip))
    finally {
      hip.close()
      cpu.close()
    }
  }

  /** The bits each backend sets for `tokens` queries at `queryStart`, over
    * `blocks` pooled keys of which `zeroed` (a fraction) are zero.
    */
  private def selection(
      tokens: Int,
      queryStart: Int,
      blocks: Int,
      zeroed: Double,
      seed: Long
  ): Unit = {
    val (heads, dimension, size, budget) = (4, 128, 4, 512)
    val queries = TestData.gaussian(seed, tokens * heads * dimension)
    val random = new scala.util.Random(seed + 1)
    val keys = TestData
      .gaussian(seed + 2, blocks * dimension)
      .grouped(dimension)
      .flatMap(row =>
        if (random.nextDouble() < zeroed) Array.fill(dimension)(0f) else row
      )
      .toArray
    val words = (blocks + 31) / 32
    bothBackends { ops =>
      val bits =
        ops.fromInts(Shape.of(tokens, words), new Array[Int](tokens * words))
      ops.selectKeyBlocks(
        ops.fromFloats(Shape.of(tokens, heads, dimension), queries),
        ops.fromFloats(Shape.of(blocks, dimension), keys),
        queryStart,
        size,
        budget,
        (1 / math.sqrt(dimension)).toFloat,
        bits
      )
      ops.toInts(bits)
    } { (cpu, hip) =>
      val differing = cpu.indices.count(i => cpu(i) != hip(i))
      val kept = cpu.map(Integer.bitCount).sum
      println(
        f"  $tokens tokens at $queryStart over $blocks blocks, ${zeroed * 100}%.0f%% zero: $kept kept, $differing words differ"
      )
      assert(differing == 0)
    }
  }

  private def attention(cases: AttentionCase*): Unit =
    cases.foreach { c =>
      bothBackends(c.run) { (cpu, hip) =>
        val comparison = Comparison.of(cpu, hip, Tolerance(4e-3, 0))
        println(
          f"  ${c.tokens}%3d queries, ${c.keyCount}%4d keys, blocks of ${c.selectionBlock.get}: ${comparison.summary}"
        )
        assert(comparison.passed)
      }
    }

  private val qwen4 = AttentionCase(
    tokens = 1,
    keyCount = 1500,
    qHeads = 16,
    kvHeads = 2,
    dimension = 256,
    causal = true,
    window = None,
    softcap = None,
    sinks = false,
    pageSize = 64,
    shuffledPages = true,
    seed = 21,
    selectionBlock = Some(4)
  )

  val tests = Tests {
    test("the choice: distinct scores, ties at zero, up to the budget") {
      selection(tokens = 1, queryStart = 2999, blocks = 750, 0.0, seed = 1)
      selection(tokens = 3, queryStart = 16000, blocks = 4001, 0.0, seed = 2)
      // fewer blocks score above 0 than the budget: the ties fill it, in
      // order, over more than one run of 256
      selection(tokens = 2, queryStart = 12000, blocks = 3001, 0.9, seed = 3)
      // under the budget: every complete block
      selection(tokens = 5, queryStart = 1000, blocks = 252, 0.5, seed = 4)
    }
    test("attention over chosen blocks: decode, verification, prefill") {
      attention(
        qwen4,
        qwen4.copy(tokens = 4, keyCount = 777),
        qwen4.copy(tokens = 40, keyCount = 600, qHeads = 4)
      )
    }
    test("blocks pooled") {
      val (groups, rows, columns) = (37, 4, 128)
      val x = TestData.gaussian(5, groups * rows * columns)
      bothBackends { ops =>
        val out = ops.allocate(DType.F32, Shape.of(groups, columns))
        ops.groupMean(ops.fromFloats(Shape.of(groups, rows, columns), x), out)
        ops.toFloats(out)
      } { (cpu, hip) =>
        val comparison = Comparison.of(cpu, hip, Tolerance(1e-6, 1e-6))
        println(s"  ${comparison.summary}")
        assert(comparison.passed)
      }
    }
  }
}
