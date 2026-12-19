package drift.backend.projects

import drift.backend.images.{Thumbnail, VideoFrames}
import drift.backend.outputs.GenerationRecords
import drift.backend.storage.{Collections, StorageService}
import drift.shared.*

import java.nio.file.{Files, Path}
import java.util.concurrent.ConcurrentHashMap
import javax.imageio.ImageIO
import scala.util.control.NonFatal

/** The cover of each project, served as bytes
  * (`specs/19-projects-and-prompt-versions.md`): the output the user chose, or
  * else the newest result - its newest image for an image project, its newest
  * video for a video project (`specs/31-project-kinds.md`).
  *
  * Which output it is, is asked of the database every time; its thumbnail is
  * made once and held until the project's cover is another file.
  */
final class ProjectCovers(
    storage: StorageService,
    records: GenerationRecords,
    outputsRoot: Path,
    maxSide: Int = ProjectCovers.DefaultMaxSide
) {

  /** An image is scaled once and held as JPEG bytes; a video too, from its
    * first frame (read by ffmpeg): the list shows stills, only the players load
    * videos. `thumbnail` is empty only for a video ffmpeg could not read,
    * served as it is.
    */
  final private case class Entry(
      source: Path,
      mimeType: String,
      thumbnail: Option[Array[Byte]]
  )

  /** The cover of each project, as last served. */
  private val entries = ConcurrentHashMap[String, Entry]()

  /** The cover for a project as bytes and their content type, or `None` when it
    * has made nothing of its kind yet - which is not a failure, just a project
    * the user has not run.
    */
  def cover(projectId: String): Option[(Array[Byte], String)] = synchronized {
    storage
      .get(Collections.projects, projectId)
      .flatMap(project => chosen(project).orElse(newest(project)))
      .flatMap((source, mimeType) =>
        Option(entries.get(projectId))
          .filter(_.source == source)
          .orElse(entryOf(source, mimeType).map { entry =>
            entries.put(projectId, entry)
            entry
          })
      )
      .flatMap(served)
  }

  /** The cover the user chose, while it can still be one: its file is there and
    * it is of the project's kind. Otherwise the newest result stands in, so
    * deleting the chosen generation or changing the kind needs nothing cleared.
    * The name arrives with a project update, from the client, so it must
    * resolve inside the outputs root.
    */
  private def chosen(project: Project): Option[(Path, String)] = {
    val root = outputsRoot.toAbsolutePath.normalize
    project.cover
      .filter(_.mimeType.startsWith(s"${project.kind.noun}/"))
      .map(cover =>
        (
          root.resolve(cover.date).resolve(cover.fileName).normalize,
          cover.mimeType
        )
      )
      .filter((source, _) =>
        source.startsWith(root) && Files.isRegularFile(source)
      )
  }

  private def newest(project: Project): Option[(Path, String)] =
    records
      .newestOutput(project.id, project.kind.noun)
      .map(output =>
        (
          outputsRoot.resolve(output.date).resolve(output.fileName),
          output.mimeType
        )
      )

  private def served(entry: Entry): Option[(Array[Byte], String)] =
    entry.thumbnail match {
      case Some(bytes) => Some((bytes, entry.mimeType))
      case None        =>
        try Some((Files.readAllBytes(entry.source), entry.mimeType))
        catch { case NonFatal(_) => None }
    }

  private def entryOf(source: Path, mimeType: String): Option[Entry] =
    if (mimeType.startsWith("video/"))
      Option.when(Files.isRegularFile(source))(
        VideoFrames
          .first(source)
          .map(frame =>
            Entry(source, "image/jpeg", Some(Thumbnail.jpeg(frame, maxSide)))
          )
          .getOrElse(Entry(source, mimeType, None))
      )
    else
      // Scaled once and held: a cover is small, and the alternative is
      // decoding a multi-megabyte PNG on every visit to the list.
      thumbnailOf(source).map(bytes => Entry(source, "image/jpeg", Some(bytes)))

  private def thumbnailOf(source: Path): Option[Array[Byte]] =
    try
      if (!Files.isRegularFile(source)) None
      else Option(ImageIO.read(source.toFile)).map(Thumbnail.jpeg(_, maxSide))
    catch {
      // A format ImageIO cannot read (WebP has no reader) is a project without
      // a cover, not an error worth surfacing.
      case NonFatal(_) => None
    }
}

object ProjectCovers {

  /** Wide enough for a tile on a high-density screen, small enough that a dozen
    * of them cost nothing to send or decode.
    */
  val DefaultMaxSide: Int = 640
}
