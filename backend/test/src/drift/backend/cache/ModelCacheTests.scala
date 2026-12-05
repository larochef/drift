package drift.backend.cache

import java.nio.file.Files

import drift.shared.{HuggingFace, SplitGguf}
import utest.*

/** Where `ModelCache` finds a HuggingFace file: the shared cache's snapshots,
  * or drift's own tree, where a file the shared cache could not take lands.
  */
object ModelCacheTests extends TestSuite {
  val tests = Tests {
    val source =
      HuggingFace("HiDream-ai/HiDream-O1-Image-Dev", "tokenizer.json")
    test("a file in drift's own tree is present") {
      val drift = Files.createTempDirectory("drift")
      val cache = ModelCache(drift, Files.createTempDirectory("hub"))
      assert(cache.resolve(source) == CacheEntry.Absent)
      val file = drift
        .resolve("models/huggingface/models--HiDream-ai--HiDream-O1-Image-Dev")
        .resolve("tokenizer.json")
      Files.createDirectories(file.getParent)
      Files.writeString(file, "{}")
      assert(cache.resolve(source) == CacheEntry.Present(file, 2))
    }
    test("a snapshot in the shared cache is present") {
      val hub = Files.createTempDirectory("hub")
      val cache = ModelCache(Files.createTempDirectory("drift"), hub)
      val file = hub
        .resolve("models--HiDream-ai--HiDream-O1-Image-Dev/snapshots/abc")
        .resolve("tokenizer.json")
      Files.createDirectories(file.getParent)
      Files.writeString(file, "{}")
      assert(cache.resolve(source) == CacheEntry.Present(file, 2))
    }
    test("a split GGUF is its first file's name, every file of it") {
      val first = "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
      assert(
        SplitGguf.parts(first) == Some(
          List(
            first,
            "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
          )
        ),
        SplitGguf.isSplit(first),
        !SplitGguf.isSplit("model-00001-of-00001.gguf"),
        SplitGguf.parts("model.gguf").isEmpty,
        SplitGguf.parts("model-00002-of-00002.gguf").isEmpty,
        SplitGguf.isLaterPart("model-00002-of-00002.gguf"),
        !SplitGguf.isLaterPart(first)
      )
    }
    test("a split GGUF is present once every file is, and weighs them all") {
      val hub = Files.createTempDirectory("hub")
      val cache = ModelCache(Files.createTempDirectory("drift"), hub)
      val split = HuggingFace(
        "unsloth/Qwen4-35B-A3B-GGUF",
        "Q/Qwen4-00001-of-00002.gguf"
      )
      val folder =
        hub.resolve("models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/abc/Q")
      Files.createDirectories(folder)
      val first = folder.resolve("Qwen4-00001-of-00002.gguf")
      Files.writeString(first, "first")
      assert(cache.resolve(split) == CacheEntry.Absent)
      Files.writeString(folder.resolve("Qwen4-00002-of-00002.gguf"), "second")
      assert(cache.resolve(split) == CacheEntry.Present(first, 11))
    }
  }
}
