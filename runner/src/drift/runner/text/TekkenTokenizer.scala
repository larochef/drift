package drift.runner.text

import drift.runner.formats.{FormatException, SafetensorsModel}

import java.lang.foreign.ValueLayout.JAVA_BYTE
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.Path
import java.util.Base64

/** Mistral's Tekken in its own format (`tekken.json`, which ComfyUI's text
  * encoders carry as a `tekken_model` tensor): a tiktoken vocabulary, whose
  * tokens are bytes by rank and whose merges are not written — two neighbours
  * merge when their bytes together are a token, the lowest rank first. The
  * special tokens take the first ids, the vocabulary follows, cut at
  * `default_vocab_size`.
  */
object TekkenTokenizer {

  private val EmbeddedName = "tekken_model"

  /** The tokenizer a safetensors text encoder carries, if it does. */
  def embedded(path: Path): Option[Tokenizer] = {
    val model = SafetensorsModel.open(path)
    try
      model.tensors
        .get(EmbeddedName)
        .map(tensor =>
          read(
            ujson.read(new String(tensor.bytes.toArray(JAVA_BYTE), UTF_8)),
            s"$path: $EmbeddedName"
          )
        )
    finally model.close()
  }

  def read(json: ujson.Value, source: String): Tokenizer = {
    val config = json("config")
    val specialCount = config("default_num_special_tokens").num.toInt
    val size = config("default_vocab_size").num.toInt
    val tokens = new Array[String](size)
    val special = json.obj
      .get("special_tokens")
      .flatMap(_.arrOpt)
      .getOrElse(
        throw new FormatException(s"$source lists no special_tokens")
      )
      .map(token => token("token_str").str -> token("rank").num.toInt)
      .toMap
    special.foreach((token, id) => tokens(id) = token)
    val vocabulary = json("vocab").arr.iterator
      .map { token =>
        val bytes = Base64.getDecoder.decode(token("token_bytes").str)
        bytes.map(byte => ByteLevel.characterOf(byte & 0xff)).mkString ->
          token("rank").num.toInt
      }
      .filter((_, rank) => rank < size - specialCount)
      .toMap
    vocabulary.foreach((token, rank) => tokens(specialCount + rank) = token)
    new Tokenizer(
      tokens,
      merges(vocabulary, specialCount),
      Pieces.ByteLevelWords(
        TokenizerJson.compile(config("pattern").str),
        ignoreMerges = true
      ),
      nfc = false,
      special,
      special.values.toSet,
      special.get("<s>")
    )
  }

  /** Every way to cut a token into two, at the token's rank. */
  private def merges(vocabulary: Map[String, Int], firstId: Int): Bpe = {
    val table = new java.util.HashMap[java.lang.Long, java.lang.Long]
    for {
      (token, rank) <- vocabulary
      cut <- 1 until token.length
      left <- vocabulary.get(token.substring(0, cut))
      right <- vocabulary.get(token.substring(cut))
    } table.put(
      ((firstId + left).toLong << 32) | (firstId + right),
      (rank.toLong << 32) | (firstId + rank)
    )
    new Bpe(table)
  }
}
