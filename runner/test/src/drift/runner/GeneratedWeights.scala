package drift.runner

import drift.runner.tensor.DType

import java.lang.foreign.MemorySegment
import java.nio.{ByteBuffer, ByteOrder}
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, Path}
import scala.collection.mutable

/** Tiny models' weights made from a formula of their names, as the fixture
  * script makes them (`fixtures/tiny_ernie_image.py`'s `generated`), so that no
  * weight file is committed.
  */
object GeneratedWeights {

  /** SplitMix64 of FNV-1a(name) + index, its top byte as a multiple of 1/128 in
    * [−1, 1); a norm's weight is 1 + v / 4, a bias v / 4, a matrix v times the
    * power of two nearest 1 / √columns, anything else v.
    */
  def values(name: String, shape: Seq[Int]): Array[Float] = {
    val seed = name
      .getBytes(UTF_8)
      .foldLeft(0xcbf29ce484222325L)((hash, byte) =>
        (hash ^ (byte & 0xff)) * 0x100000001b3L
      )
    def scaled(v: Double): Double =
      if (name.endsWith(".bias")) v / 4
      else if (!name.endsWith(".weight")) v
      else if (shape.size == 1) 1 + v / 4
      else
        v * math.pow(
          2,
          math.rint(math.log(1 / math.sqrt(shape(1))) / math.log(2))
        )
    Array.tabulate(shape.product) { index =>
      var z = seed + (index + 1) * 0x9e3779b97f4a7c15L
      z = (z ^ (z >>> 30)) * 0xbf58476d1ce4e5b9L
      z = (z ^ (z >>> 27)) * 0x94d049bb133111ebL
      z = z ^ (z >>> 31)
      scaled(((z >>> 56) - 128) / 128.0).toFloat
    }
  }

  /** The value of every fp8 E4M3 byte, NaN's left out. */
  private lazy val fp8Values: Seq[(Byte, Float)] = {
    val codes = Array.tabulate(256)(_.toByte)
    codes.toSeq
      .zip(DType.F8E4M3.decode(MemorySegment.ofArray(codes), codes.length))
      .filterNot(_._2.isNaN)
  }

  /** The nearest fp8 E4M3 byte and its value. */
  private def fp8(value: Float): (Byte, Float) =
    fp8Values.minBy((_, stored) => math.abs(stored - value))

  /** A safetensors file of generated tensors and of scalars, in F32. With
    * `fp8Rounded` the values are fp8 E4M3's nearest; with `inFp8` they are
    * stored so, every tensor, under `prefix`.
    */
  def write(
      file: Path,
      shapes: Seq[(String, Seq[Int])],
      scalars: Seq[(String, Float)] = Nil,
      fp8Rounded: Boolean = false,
      inFp8: Boolean = false,
      prefix: String = ""
  ): Unit = {
    val tensors = shapes.map((name, shape) =>
      (name, shape, values(name, shape))
    ) ++ scalars.map((name, value) => (name, Nil, Array(value)))
    val size = if (inFp8) 1 else 4
    val offsets =
      tensors.scanLeft(0)((at, tensor) => at + size * tensor._3.length)
    val header = ujson.Obj.from(
      tensors.zip(offsets.zip(offsets.tail)).map {
        case ((name, shape, _), (first, last)) =>
          s"$prefix$name" -> ujson.Obj(
            "dtype" -> (if (inFp8) "F8_E4M3" else "F32"),
            "shape" -> shape,
            "data_offsets" -> Seq(first, last)
          )
      }
    )
    val text = ujson.write(header)
    val json = (text + " " * ((8 - text.length % 8) % 8)).getBytes(UTF_8)
    val buffer = ByteBuffer
      .allocate(8 + json.length + offsets.last)
      .order(ByteOrder.LITTLE_ENDIAN)
    buffer.putLong(json.length.toLong).put(json)
    // a generated value is one of few: each rounded once
    val rounded = mutable.Map.empty[Float, (Byte, Float)]
    def nearest(value: Float) = rounded.getOrElseUpdate(value, fp8(value))
    tensors.foreach(_._3.foreach { value =>
      if (inFp8) buffer.put(nearest(value)._1)
      else buffer.putFloat(if (fp8Rounded) nearest(value)._2 else value)
    })
    Files.write(file, buffer.array())
  }

  /** `body` in a folder of its own, deleted after it. */
  def inFolder[A](body: Path => A): A = {
    val folder = Files.createTempDirectory("drift-generated")
    try body(folder)
    finally {
      folder.toFile.listFiles.foreach(_.delete())
      Files.delete(folder)
    }
  }
}
