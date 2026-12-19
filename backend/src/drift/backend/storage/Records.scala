package drift.backend.storage

import com.github.plokhotnyuk.jsoniter_scala.core.*

/** How a record is read from the database and written to it. */
private[backend] object Records {

  // Without the excerpt of the record jsoniter adds to what is wrong with it:
  // a token may be in it.
  private val reading = ReaderConfig.withAppendHexDumpToParseException(false)

  /** The record, or why this drift cannot read it: in terms of its fields,
    * never of what they hold.
    */
  def read[T](text: String)(using JsonValueCodec[T]): Either[String, T] =
    try Right(readFromString[T](text, reading))
    catch {
      case error: JsonReaderException =>
        Left(
          error.getMessage
            .replaceFirst("(?s), offset: .*", "")
            .replaceFirst("(?s)^illegal enum value .*", "illegal enum value")
        )
    }

  def write[T](value: T)(using JsonValueCodec[T]): String = writeToString(value)
}
