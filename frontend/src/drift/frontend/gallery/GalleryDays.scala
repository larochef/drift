package drift.frontend.gallery

import drift.frontend.services.*
import drift.frontend.services.HistoryService.Command
import drift.shared.*

import scala.util.*

import com.raquo.laminar.api.L.*

/** The days a view of the gallery shows: those holding something its filters
  * keep, which the backend finds without the page reading them
  * (`specs/12-gallery.md`). They are read a few at a time, the newest first.
  */
final class GalleryDays(
    historyService: HistoryService,
    filters: GalleryFilterState,
    /** What the view asks for beyond its filters. */
    narrowed: Signal[HistoryFilter => HistoryFilter] = Val(identity),
    /** Whether the view is there to be seen: hidden, it asks for nothing. */
    active: Signal[Boolean] = Val(true)
) {
  private val listFn = ApiClient.stream(listHistoryDays)

  private val filter: Signal[HistoryFilter] =
    filters.asked.combineWith(narrowed).map((asked, by) => by(asked)).distinct

  /** The last answer, and the filter it is for. */
  private val answered = Var(Option.empty[(HistoryFilter, List[HistoryDay])])

  /** The filter whose first days were asked for. */
  private var begun = Option.empty[HistoryFilter]

  /** The days the current filter keeps, or none while they are asked for.
    * Without a filter they are the history's own.
    */
  private val listing: Signal[Option[(HistoryFilter, List[HistoryDay])]] =
    Signal
      .combine(
        filter,
        answered.signal,
        historyService.days,
        historyService.daysLoaded
      )
      .map((filter, answered, all, loaded) =>
        if (filter == HistoryFilter.none) Option.when(loaded)(filter -> all)
        else answered.filter(_._1 == filter)
      )
      .distinct

  /** Whether the days are those of the current filter. */
  val listed: Signal[Boolean] = listing.map(_.isDefined).distinct

  /** The days to show, newest first, each with how many the filter keeps. While
    * they are asked for, those the page has read already: it can tell by itself
    * what they hold.
    */
  val days: Signal[List[HistoryDay]] =
    listing
      .combineWith(historyService.days, historyService.generationsByDay)
      .map((listing, all, read) =>
        listing.fold(all.filter(day => read.contains(day.date)))(_._2)
      )
      .distinct

  /** The days to show that have not been read. */
  val unread: Signal[List[HistoryDay]] =
    days
      .combineWith(historyService.generationsByDay)
      .map((days, read) => days.filterNot(day => read.contains(day.date)))
      .distinct

  /** The generations read so far that the filters keep, newest first, down to
    * the first day that is not read: what is below it would come in between.
    */
  val generations: Signal[List[Generation]] =
    days
      .combineWith(historyService.generationsByDay, filters.filter)
      .map((days, read, matches) =>
        days
          .map(day => read.get(day.date))
          .takeWhile(_.isDefined)
          .flatMap(_.getOrElse(Nil))
          .filter(matches)
      )

  // Mirror, for an answer that does not come.
  private val all = Var(List.empty[HistoryDay])

  val effects: Modifier[HtmlElement] = Seq(
    historyService.days --> all,
    // What the history holds may change what the filter keeps of it: one more
    // generation, one less, one moved to another project.
    EventStream
      .merge(
        filter.combineWith(active).changes.mapTo(()),
        historyService.days.changes.mapTo(()),
        historyService.events.mapTo(()),
        EventStream.fromValue(())
      )
      .debounce(250)
      .sample(filter, active)
      .collect {
        case (filter, true) if filter != HistoryFilter.none => filter
      }
      .flatMapSwitch(filter =>
        listFn(filter).recoverToTry.map(answer => (filter, answer))
      ) --> Observer[(HistoryFilter, Try[List[HistoryDay]])] {
      case (filter, Success(days)) => answered.set(Some(filter -> days))
      // Nothing is left out for good: without the backend's answer, every day
      // is offered, and shows what it has once it is read
      case (filter, Failure(_)) => answered.set(Some(filter -> all.now()))
    },
    listing.combineWith(active, historyService.generationsByDay) --> Observer[
      (
          Option[(HistoryFilter, List[HistoryDay])],
          Boolean,
          Map[String, List[Generation]]
      )
    ] {
      case (Some((filter, days)), true, read) if !begun.contains(filter) =>
        begun = Some(filter)
        GalleryDays
          .first(days)
          .filterNot(day => read.contains(day.date))
          .foreach(day => historyService.push(Command.LoadDay(day.date)))
      case (_, false, _) => begun = None
      case _             => ()
    }
  )

  /** A button that reads some more of what is left, gone once nothing is. */
  def more(
      label: List[HistoryDay] => String,
      next: List[HistoryDay] => List[HistoryDay]
  ): HtmlElement = div(
    child <-- unread.map {
      case Nil  => emptyNode
      case left =>
        button(
          cls := "button mt-4",
          label(left),
          onClick --> (_ =>
            next(left)
              .foreach(day => historyService.push(Command.LoadDay(day.date)))
          )
        )
    }
  )
}

object GalleryDays {

  /** The newest of these days, until two dozen generations are covered: enough
    * to fill the screen.
    */
  def first(days: List[HistoryDay]): List[HistoryDay] = {
    val before = days.scanLeft(0)(_ + _.count)
    days.zip(before).takeWhile(_._2 < 24).map(_._1)
  }
}
