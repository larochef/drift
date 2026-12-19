package drift.frontend.gallery

import drift.frontend.components.{Component, ScrollLock}

import com.raquo.laminar.api.L.*
import org.scalajs.dom

/** A picture at its real size over the page, one of its pixels to one of the
  * page's (`specs/12-gallery.md`): it opens on the point that was clicked and
  * scrolls where it is larger than the window. A click closes it; Escape is the
  * detail view's to handle, which would otherwise close along with it.
  */
class FullSizePicture(
    shown: FullSizePicture.Shown,
    /** The file's own size, once known: the room it takes before it has loaded.
      */
    size: Signal[Option[ViewedImage]],
    onClose: () => Unit
) extends Component {

  /** Gives the picture its room, then brings the clicked point to the middle of
    * the window, or as near as the picture's edges allow.
    */
  private def place(view: dom.html.Element, width: Int, height: Int): Unit = {
    view.style.setProperty("--picture-width", s"${width}px")
    view.style.setProperty("--picture-height", s"${height}px")
    view.scrollLeft = shown.at.x * width - view.clientWidth / 2.0
    view.scrollTop = shown.at.y * height - view.clientHeight / 2.0
  }

  lazy val element: HtmlElement = div(
    cls := "gallery-full-view",
    ScrollLock.whileMounted,
    // Focused, so the arrow keys scroll it
    tabIndex := -1,
    onMountFocus,
    onClick --> (_ => onClose()),
    inContext(view =>
      size
        .map(_.map(image => (image.width, image.height)))
        .distinct --> (_.foreach((width, height) =>
        place(view.ref, width, height)
      ))
    ),
    img(
      src := shown.url,
      alt := "",
      // The copy already on screen stands in while the file loads
      styleAttr := s"background-image: url('${shown.previewUrl}');"
    ),
    button(cls := "delete is-large", aria.label := "close")
  )
}

object FullSizePicture {

  /** A point of a picture, each axis from 0 to 1. */
  case class Point(x: Double, y: Double)

  object Point {

    /** Where an event landed on the element handling it. */
    def of(event: dom.MouseEvent): Point = {
      val rect = event.currentTarget
        .asInstanceOf[dom.html.Element]
        .getBoundingClientRect()
      def at(value: Double, start: Double, length: Double) =
        if (length <= 0) 0.5 else (value - start) / length
      Point(
        at(event.clientX, rect.left, rect.width),
        at(event.clientY, rect.top, rect.height)
      )
    }
  }

  /** What is opened, and the point it opens on. */
  case class Shown(url: String, previewUrl: String, at: Point)
}
