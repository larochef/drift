package drift.backend.cache

import drift.shared.{ShardedSafetensors, SplitGguf}

import java.nio.file.{Files, Path}
import scala.util.control.NonFatal

/** The files a model in several is made of (`specs/34-sharded-safetensors.md`):
  * a split safetensors model's shards, listed by the index that names it, or
  * every file of a split GGUF, named by its first.
  */
object ModelParts {

  /** Whether a model so named is in several files. */
  def isSplit(filename: String): Boolean =
    ShardedSafetensors.isIndex(filename) || SplitGguf.isSplit(filename)

  /** The files holding the model's weights when every one is readable; None for
    * a model in one file, or one with a file missing.
    */
  def complete(path: Path): Option[List[Path]] =
    SafetensorsIndex
      .completeShards(path)
      .orElse(
        Option(path.getFileName)
          .flatMap(name => SplitGguf.parts(name.toString))
          .filter(_.size > 1)
          .map(_.map(path.resolveSibling))
          .filter(_.forall(readable))
      )

  private def readable(file: Path): Boolean =
    try Files.isRegularFile(file) && Files.isReadable(file)
    catch { case NonFatal(_) => false }
}
