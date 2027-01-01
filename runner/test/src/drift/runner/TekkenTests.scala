package drift.runner

import java.util.Base64

import drift.runner.formats.{GgufFile, GgufValue}
import drift.runner.text.{GgufTokenizer, TekkenTokenizer}

import utest.*

/** Tekken read from Mistral's own format, on a vocabulary made for the test:
  * the bytes, then `words` in rank order.
  */
object TekkenTests extends TestSuite {

  private def tokenizer(words: String*) = {
    val bytes = (0 until 256).map(byte => Array(byte.toByte)) ++
      words.map(_.getBytes("UTF-8"))
    TekkenTokenizer.read(
      ujson.Obj(
        "config" -> ujson.Obj(
          "pattern" -> " ?\\p{L}+|\\s+",
          "default_num_special_tokens" -> 3,
          // the last word is past the end: the model has no row for it
          "default_vocab_size" -> (3 + bytes.size - 1)
        ),
        "special_tokens" -> ujson.Arr.from(
          Seq("<unk>", "<s>", "</s>").zipWithIndex.map((token, id) =>
            ujson.Obj("rank" -> id, "token_str" -> token)
          )
        ),
        "vocab" -> ujson.Arr.from(
          bytes.zipWithIndex.map((token, rank) =>
            ujson.Obj(
              "rank" -> rank,
              "token_bytes" -> Base64.getEncoder.encodeToString(token)
            )
          )
        )
      ),
      "a test's tekken"
    )
  }

  /** The ids of "ab" from a GGUF of pre-tokenizer `pre` and a vocabulary of
    * five, `<s>` at 1.
    */
  private def ggufIds(pre: String, more: (String, GgufValue)*): Seq[Int] = {
    def texts(values: String*) =
      GgufValue.Array(values.map(GgufValue.Text(_)).toVector)
    val file = new GgufFile(
      source = "a test's gguf",
      version = 3,
      metadata = Map(
        "tokenizer.ggml.model" -> GgufValue.Text("gpt2"),
        "tokenizer.ggml.pre" -> GgufValue.Text(pre),
        "tokenizer.ggml.tokens" -> texts("<unk>", "<s>", "a", "b", "ab"),
        "tokenizer.ggml.token_type" -> GgufValue.Array(
          Vector(3, 3, 1, 1, 1).map(GgufValue.Integer(_))
        ),
        "tokenizer.ggml.merges" -> texts("a b")
      ) ++ more,
      alignment = 32,
      tensors = Map.empty,
      unsupported = Map.empty
    )
    GgufTokenizer.read(file).encode("ab", addSpecial = true).toSeq
  }

  val tests = Tests {
    test("a GGUF's: pixtral is tekken, <s> first unless the file says no") {
      val add = "tokenizer.ggml.add_bos_token"
      Seq("tekken", "pixtral").foreach { pre =>
        assert(ggufIds(pre) == Seq(1, 4))
        assert(ggufIds(pre, add -> GgufValue.Bool(false)) == Seq(4))
        assert(
          ggufIds(
            pre,
            add -> GgufValue.Bool(true),
            "tokenizer.ggml.bos_token_id" -> GgufValue.Integer(0)
          ) == Seq(0, 4)
        )
      }
      // a name whose files always say: nothing added
      assert(ggufIds("qwen2") == Seq(4))
    }
    val words = Seq("bc", "ab", "abc", " d", "abcx", "é", "zz")
    val read = tokenizer(words*)
    def id(word: String) = 3 + 256 + words.indexOf(word)
    def byte(character: Char) = 3 + character.toInt
    def encode(text: String) = read.encode(text, addSpecial = false).toSeq
    test("the lowest rank merges first, whatever the cut") {
      assert(encode("abc") == Seq(id("abc")))
      // "bc" before "ab", then "abc" from a + bc
      assert(encode("abcd") == Seq(id("abc"), byte('d')))
      assert(encode("abb") == Seq(id("ab"), byte('b')))
      assert(encode("ab d é") == Seq(id("ab"), id(" d"), byte(' '), id("é")))
    }
    test("a word in the vocabulary is taken whole; one cut off it is not") {
      assert(encode("abcx") == Seq(id("abcx")))
      assert(encode("zz") == Seq(byte('z'), byte('z')))
    }
    test("special tokens: matched in the text, <s> put before it") {
      assert(
        read.encode("</s>ab", addSpecial = true).toSeq == Seq(1, 2, id("ab"))
      )
      assert(read.encode("", addSpecial = true).toSeq == Seq(1))
      assert(read.decode(encode("abcd é"), skipSpecial = true) == "abcd é")
    }
  }
}
