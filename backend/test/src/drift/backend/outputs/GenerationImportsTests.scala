package drift.backend.outputs

import drift.backend.outputs.GenerationHistory
import drift.backend.outputs.GenerationImports
import drift.backend.storage.TestDatabase
import drift.shared.*
import utest.*

import java.awt.image.BufferedImage
import java.io.ByteArrayOutputStream
import java.nio.file.Files
import java.util.Base64
import javax.imageio.ImageIO

/** Importing an image into the gallery (`specs/30`). Worth testing because the
  * entry is only useful if the rest of drift takes it for a generation: the id
  * the history matches on, the file naming its deletes rely on, a record that
  * reads back.
  */
object GenerationImportsTests extends TestSuite {

  private def dataUrl(format: String, mime: String): String = {
    val out = ByteArrayOutputStream()
    ImageIO.write(BufferedImage(8, 6, BufferedImage.TYPE_INT_RGB), format, out)
    s"data:$mime;base64,${Base64.getEncoder.encodeToString(out.toByteArray)}"
  }

  val tests = Tests {
    test("an import is a gallery entry the history reads back") {
      val root = Files.createTempDirectory("drift-imports")
      val records = GenerationRecords(TestDatabase.empty())
      val imported = GenerationImports(root, records)
        .importImage(ImageImport("holiday.jpg", dataUrl("jpeg", "image/jpeg")))
        .toOption
        .get
      val output = imported.outputs.head
      assert(imported.kind == "import")
      assert(GenerationHistory.isGenerationId(imported.id))
      assert(output.fileName == s"${imported.id}-0.jpeg")
      assert(output.mimeType == "image/jpeg")
      assert(
        Files.isRegularFile(root.resolve(output.date).resolve(output.fileName))
      )
      assert(records.day(output.date) == List(imported))
      assert(imported.importedFileName.contains("holiday.jpg"))
    }
    test("a video is moved in under the container its bytes say") {
      val root = Files.createTempDirectory("drift-imports")
      def upload(bytes: Array[Byte]) =
        Files.write(Files.createTempFile("drift-upload", ".bin"), bytes)
      val ebml = Array(0x1a, 0x45, 0xdf, 0xa3).map(_.toByte)
      val webm =
        upload(ebml ++ "\u0001B\u0082\u0084webm".getBytes("ISO-8859-1"))
      val imported =
        GenerationImports(root, GenerationRecords(TestDatabase.empty()))
          .importVideo("clip.mp4", webm)
          .toOption
          .get
      val output = imported.outputs.head
      assert(imported.kind == "import")
      assert(output.fileName == s"${imported.id}-0.webm")
      assert(output.mimeType == "video/webm")
      assert(
        Files.isRegularFile(root.resolve(output.date).resolve(output.fileName))
      )
      assert(!Files.exists(webm))
      assert(imported.importedFileName.contains("clip.mp4"))

      val quickTime = upload(Array[Byte](0, 0, 0, 20) ++ "ftypqt  ".getBytes)
      assert(GenerationImports.videoFormatOf(quickTime).contains("mov"))
      val mp4 = upload(Array[Byte](0, 0, 0, 24) ++ "ftypisom".getBytes)
      assert(GenerationImports.videoFormatOf(mp4).contains("mp4"))

      val text = upload("not a video".getBytes)
      assert(
        GenerationImports(root, GenerationRecords(TestDatabase.empty()))
          .importVideo("notes.webm", text)
          .isLeft
      )
      assert(!Files.exists(text))
    }
    test("the format comes from the bytes, not the name or the mime type") {
      val root = Files.createTempDirectory("drift-imports")
      val imported =
        GenerationImports(root, GenerationRecords(TestDatabase.empty()))
          .importImage(
            ImageImport("mislabelled.jpg", dataUrl("png", "image/jpeg"))
          )
          .toOption
          .get
      assert(imported.outputs.head.format == "png")
    }
    test("anything but PNG or JPEG is refused and leaves nothing behind") {
      val root = Files.createTempDirectory("drift-imports")
      val refused = GenerationImports(
        root,
        GenerationRecords(TestDatabase.empty())
      )
        .importImage(ImageImport("animation.gif", dataUrl("gif", "image/gif")))
      assert(refused.isLeft)
      assert(Files.list(root).count() == 0)
    }
  }
}
