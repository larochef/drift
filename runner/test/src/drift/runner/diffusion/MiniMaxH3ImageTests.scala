package drift.runner.diffusion

import drift.runner.models.MiniMaxH3Config

import utest.*

/** MiniMax-H3-Image's sampling rules: its canvas, its levels, and how its
  * distilled output heads combine.
  */
object MiniMaxH3ImageTests extends TestSuite {
  private val grid = MiniMaxH3Config.PddSigmas

  val tests = Tests {
    test("a small picture is generated on a 4-megapixel canvas, sides of 32") {
      assert(MiniMaxH3ImagePipeline.canvas(1024, 1024) == (2048, 2048))
      assert(MiniMaxH3ImagePipeline.canvas(4096, 4096) == (4096, 4096))
      // each side rounded to the nearest 32, half to even as diffusers does
      assert(MiniMaxH3ImagePipeline.canvas(1536, 864) == (2720, 1536))
      assert(MiniMaxH3ImagePipeline.canvas(5472, 3072) == (5472, 3072))
    }
    test("six steps are the distilled levels, others spread over them") {
      assert(MiniMaxH3ImagePipeline.levels(6) == grid)
      assert(MiniMaxH3ImagePipeline.levels(3) == Seq(0, 2, 4, 6).map(grid))
      val twelve = MiniMaxH3ImagePipeline.levels(12)
      assert(twelve.size == 13, twelve.last == 0f)
      assert(twelve.indices.filter(_ % 2 == 0).map(twelve) == grid)
      assert(math.abs(twelve(1) - (grid(0) + grid(1)) / 2) < 1e-6)
    }
    test("a distilled step reads the base head and its own offset") {
      (0 until 6).foreach { step =>
        val weights =
          MiniMaxH3Config.pddWeights(grid(step), grid(step + 1), 6).toSeq
        val expected =
          (0 until 6).map(i =>
            if (i == 0 || (i == step && step > 0)) 1f else 0f
          )
        assert(weights == expected)
      }
    }
    test("a step over several distilled ones weighs their offsets by share") {
      val weights = MiniMaxH3Config.pddWeights(grid(2), grid(4), 6)
      val span = grid(2) - grid(4)
      assert(weights(0) == 1f, weights(1) == 0f, weights(5) == 0f)
      assert(math.abs(weights(2) - (grid(2) - grid(3)) / span) < 1e-6)
      assert(math.abs(weights(3) - (grid(3) - grid(4)) / span) < 1e-6)
    }
  }
}
