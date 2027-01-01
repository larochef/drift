package drift.runner

import drift.runner.lora.Lora
import drift.runner.models.Flux2.Grid
import drift.runner.models.{ErnieImage, Mistral}
import drift.runner.ops.Ops
import drift.runner.tensor.{DType, Shape}

import java.nio.file.{Files, Path}

/** The tiny ERNIE-Image transformer and its Ministral 3
  * (`fixtures/tiny_ernie_image.py`) on a backend, their weights generated.
  */
object TinyErnieImageCase {

  private val (hidden, mlp, textWidth, channels) = (256, 384, 64, 16)
  private val (grid, textTokens) = (Grid(3, 4), 7)

  private lazy val golden =
    ujson.read(Files.readString(Fixtures.path("tiny/ernie_image.json")))

  private def relativeError(actual: Array[Float], name: String): Double = {
    val expected = golden(name).arr.map(_.num).toArray
    assert(actual.length == expected.length)
    expected.indices.map(i => math.abs(actual(i) - expected(i))).max /
      expected.map(math.abs).max
  }

  private def affine(name: String, outputs: Int, inputs: Int) =
    Seq(s"$name.weight" -> Seq(outputs, inputs), s"$name.bias" -> Seq(outputs))

  def writeTransformer(file: Path): Unit =
    GeneratedWeights.write(file, transformerShapes)

  private val transformerShapes: Seq[(String, Seq[Int])] =
    Seq(
      "x_embedder.proj.weight" -> Seq(hidden, channels, 1, 1),
      "x_embedder.proj.bias" -> Seq(hidden),
      "text_proj.weight" -> Seq(hidden, textWidth)
    ) ++ affine("time_embedding.linear_1", hidden, hidden) ++
      affine("time_embedding.linear_2", hidden, hidden) ++
      affine("adaLN_modulation.1", 6 * hidden, hidden) ++
      affine("final_norm.linear", 2 * hidden, hidden) ++
      affine("final_linear", channels, hidden) ++
      (0 until 2).flatMap { i =>
        val attention = s"layers.$i.self_attention"
        Seq("to_q", "to_k", "to_v", "to_out.0").map(part =>
          s"$attention.$part.weight" -> Seq(hidden, hidden)
        ) ++ Seq(
          s"$attention.norm_q.weight" -> Seq(128),
          s"$attention.norm_k.weight" -> Seq(128),
          s"layers.$i.adaLN_sa_ln.weight" -> Seq(hidden),
          s"layers.$i.adaLN_mlp_ln.weight" -> Seq(hidden),
          s"layers.$i.mlp.gate_proj.weight" -> Seq(mlp, hidden),
          s"layers.$i.mlp.up_proj.weight" -> Seq(mlp, hidden),
          s"layers.$i.mlp.linear_fc2.weight" -> Seq(hidden, mlp)
        )
      }

  /** The error of a checkpoint whose every tensor is fp8 E4M3, biases and norms
    * too, under ComfyUI's prefix (Civitai's), against the same values in F32.
    */
  def fp8Error(ops: Ops): Double = GeneratedWeights.inFolder { folder =>
    val (plain, fp8) =
      (folder.resolve("f32.safetensors"), folder.resolve("fp8.safetensors"))
    GeneratedWeights.write(plain, transformerShapes, fp8Rounded = true)
    GeneratedWeights.write(
      fp8,
      transformerShapes,
      inFp8 = true,
      prefix = "model.diffusion_model."
    )
    def velocity(file: Path): Array[Float] = {
      val model = ErnieImage.open(ops, file)
      try velocityOf(ops, model)
      finally model.close()
    }
    val (expected, actual) = (velocity(plain), velocity(fp8))
    expected.zip(actual).map((e, a) => math.abs(e - a)).max /
      expected.map(math.abs).max
  }

  private def velocityOf(ops: Ops, model: ErnieImage): Array[Float] = {
    def input(name: String, rows: Int, columns: Int) = ops.fromFloats(
      Shape.of(rows, columns),
      GeneratedWeights.values(name, Seq(rows, columns))
    )
    val latents = input("latents", grid.tokens, channels)
    val text = ops.allocate(DType.F32, Shape.of(textTokens, hidden))
    model.embedText(input("text", textTokens, textWidth), text)
    val out = ops.allocate(DType.F32, latents.shape)
    model.velocity(latents, grid, text, 0.62f, out)
    ops.toFloats(out)
  }

  private def writeLora(file: Path): Unit = {
    def pair(stem: String, down: String, up: String, out: Int, in: Int) = Seq(
      s"$stem.$down.weight" -> Seq(4, in),
      s"$stem.$up.weight" -> Seq(out, 4)
    )
    val toOut = "transformer.layers.1.self_attention.to_out.0"
    val gate = "lora_unet_layers_1_mlp_gate_proj"
    GeneratedWeights.write(
      file,
      pair(
        "transformer.layers.0.self_attention.to_q",
        "lora_A",
        "lora_B",
        hidden,
        hidden
      ) ++ pair(toOut, "lora_A", "lora_B", hidden, hidden) ++
        pair(gate, "lora_down", "lora_up", mlp, hidden) ++
        pair("transformer.text_proj", "lora_A", "lora_B", hidden, textWidth) ++
        pair(
          "transformer.adaLN_modulation.1",
          "lora_A",
          "lora_B",
          6 * hidden,
          hidden
        ),
      Seq(s"$toOut.alpha" -> 2f, s"$gate.alpha" -> 2f)
    )
  }

  /** The errors of a velocity, of the same with the LoRA at 0.8 (every target
    * matched), and of it again without: each relative to the largest value.
    */
  def velocityErrors(ops: Ops): (Double, Double, Double) =
    GeneratedWeights.inFolder { folder =>
      writeTransformer(folder.resolve("model.safetensors"))
      writeLora(folder.resolve("lora.safetensors"))
      val model = ErnieImage.open(ops, folder.resolve("model.safetensors"))
      val lora = Lora.open(ops, folder.resolve("lora.safetensors"))
      try {
        def error(name: String) =
          relativeError(velocityOf(ops, model), name)
        val plain = error("velocity")
        val unmatched = model.useLoras(Seq(lora -> 0.8f))
        assert(unmatched.isEmpty)
        val withLora = error("lora_velocity")
        model.useLoras(Nil)
        (plain, withLora, error("velocity"))
      } finally {
        lora.close()
        model.close()
      }
    }

  /** The error of Ministral 3's residual stream before its last layer, under
    * YaRN.
    */
  def encoderError(ops: Ops): Double = GeneratedWeights.inFolder { folder =>
    GeneratedWeights.write(
      folder.resolve("model.safetensors"),
      Seq(
        "model.embed_tokens.weight" -> Seq(320, 64),
        "model.norm.weight" -> Seq(64)
      ) ++ (0 until 3).flatMap { i =>
        val layer = s"model.layers.$i"
        Seq(
          s"$layer.input_layernorm.weight" -> Seq(64),
          s"$layer.post_attention_layernorm.weight" -> Seq(64),
          s"$layer.self_attn.q_proj.weight" -> Seq(256, 64),
          s"$layer.self_attn.k_proj.weight" -> Seq(128, 64),
          s"$layer.self_attn.v_proj.weight" -> Seq(128, 64),
          s"$layer.self_attn.o_proj.weight" -> Seq(64, 256),
          s"$layer.mlp.gate_proj.weight" -> Seq(128, 64),
          s"$layer.mlp.up_proj.weight" -> Seq(128, 64),
          s"$layer.mlp.down_proj.weight" -> Seq(64, 128)
        )
      }
    )
    Files.writeString(
      folder.resolve("config.json"),
      """{"num_hidden_layers": 3, "hidden_size": 64, "intermediate_size": 128,
        | "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64,
        | "rms_norm_eps": 1e-5, "vocab_size": 320,
        | "rope_parameters": {"rope_type": "yarn", "rope_theta": 10000.0,
        |  "factor": 16.0, "original_max_position_embeddings": 64,
        |  "beta_fast": 32.0, "beta_slow": 1.0, "mscale": 1.0,
        |  "mscale_all_dim": 1.0}}""".stripMargin
    )
    val model = Mistral.open(ops, folder.resolve("model.safetensors"))
    try {
      val ids = Array.tabulate(20)(_ * 37 % 320)
      val out = ops.allocate(DType.F32, Shape.of(ids.length, 64))
      model.encode(ids, Seq(2), out)
      relativeError(ops.toFloats(out), "hidden")
    } finally model.close()
  }
}
