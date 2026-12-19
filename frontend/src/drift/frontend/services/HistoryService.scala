package drift.frontend.services

import drift.shared.*

import scala.concurrent.duration.DurationInt
import scala.util.*

import com.raquo.laminar.api.L.*
import org.scalajs.dom

object HistoryService {
  enum Command {
    case LoadDays
    case LoadDay(date: String)

    /** Loads whatever day holds this generation — for a page shown one
      * generation by its URL, which may be older than the days it loads up
      * front. A generation already loaded costs nothing.
      */
    case LoadGeneration(generationId: String)
    case Delete(date: String, generationId: String)

    /** An image from outside drift, as a gallery entry of its own (`specs/30`).
      */
    case Import(image: ImageImport)

    /** A video from outside drift, likewise; the file itself is sent. */
    case ImportVideo(file: dom.File)

    /** Entries given to a project, or taken out of any (`specs/19`). */
    case Move(generations: List[Generation], projectId: Option[String])
  }
  enum Event {
    case Deleted(generationId: String)
    case Imported(generation: Generation)

    /** Every entry a move rewrote, what was derived from the moved ones
      * included.
      */
    case Moved(generations: List[Generation])
  }

  /** Where the last move stands, for whatever asked for it to say so: `ids` are
    * the entries asked for, `rewritten` counts what was derived from them too.
    */
  enum MoveState {
    case Idle
    case Moving(ids: Set[String])
    case Done(ids: Set[String], projectId: Option[String], rewritten: Int)
    case Failed(ids: Set[String])
  }
}

/** The gallery's read side (`specs/12-gallery.md`): the day index and which
  * days are loaded so far. A day is loaded on demand — days are the paging —
  * and what a loaded day holds is a view of the generations the page knows
  * (`GenerationStore`): a generation that completes while the gallery is open
  * is in its day without the listing being fetched again.
  */
class HistoryService(statusSocket: StatusSocketService, store: GenerationStore)
    extends ServiceErrors {
  import HistoryService.{Command, Event}

  private val daysFn = ApiClient.stream(listHistoryDays)
  private val configurationsFn = ApiClient.stream(listHistoryConfigurations)
  private val dayFn = ApiClient.stream(listHistoryDay)
  private val dayOfFn = ApiClient.stream(findHistoryGenerationDay)
  private val deleteFn = ApiClient.stream(deleteHistoryGeneration)
  private val importFn = ApiClient.streamWithFailureReason(importHistoryImage)

  /** A video is as long to send as it is large. */
  private val moveFn = ApiClient.streamWithFailureReason(moveHistoryGenerations)

  private val _moveState = Var[HistoryService.MoveState](
    HistoryService.MoveState.Idle
  )
  val moveState: Signal[HistoryService.MoveState] = _moveState.signal
  private val importVideoFn =
    ApiClient.streamWithFailureReason(importHistoryVideo, within = 30.minutes)

  /** The index as the backend listed it: every day and how many it holds. */
  private val _days = Var(List.empty[HistoryDay])

  /** The run configurations of everything the gallery holds, by id, as last
    * listed with the days.
    */
  private val _configurations = Var(List.empty[String])
  val configurations: Signal[List[String]] = _configurations.signal

  /** The days whose listing has been read. */
  private val _loadedDays = Var(Set.empty[String])

  private def byDay(
      all: Map[String, Generation],
      loaded: Set[String]
  ): Map[String, List[Generation]] = {
    val filed = all.values.toList
      .filter(GenerationStore.recorded)
      .groupBy(g => GenerationStore.dayOf(g).getOrElse(""))
    loaded.map(date => date -> newestFirst(filed.getOrElse(date, Nil))).toMap
  }

  /** Whether the index has answered at least once — an empty gallery must say
    * "nothing yet", not look like it is still loading.
    */
  private val _daysLoaded = Var(false)
  val daysLoaded: Signal[Boolean] = _daysLoaded.signal

  /** The loaded days' generations, each list newest first; a loaded day that
    * holds nothing any more is there, empty.
    */
  val generationsByDay: Signal[Map[String, List[Generation]]] =
    store.byId
      .combineWith(_loadedDays.signal)
      .map(byDay)
      .distinct

  private def generationsByDayNow: Map[String, List[Generation]] =
    byDay(store.now, _loadedDays.now())

  /** Every day with recorded generations, newest first: a loaded day counts
    * what it holds now, and is gone once it holds nothing.
    */
  val days: Signal[List[HistoryDay]] =
    _days.signal
      .combineWith(generationsByDay)
      .map((index, loaded) =>
        index.flatMap(day =>
          loaded.get(day.date) match {
            case None       => Some(day)
            case Some(Nil)  => None
            case Some(list) => Some(day.copy(count = list.size))
          }
        )
      )
      .distinct

  private val _loadingDays = Var(Set.empty[String])
  val loadingDays: Signal[Set[String]] = _loadingDays.signal

  /** Generations already seen on a day that is not loaded — every push repeats
    * a session's whole list, and the index is re-read once for each.
    */
  private var folded = Set.empty[String]

  private val cmdBus = new EventBus[Command]
  private val evtBus = new EventBus[Event]

  val events: EventStream[Event] = evtBus.events

  def push(command: Command): Unit = cmdBus.writer.onNext(command)

  private def newestFirst(list: List[Generation]): List[Generation] =
    list.sortBy(-_.submittedAt)

  private def byDateDescending(days: List[HistoryDay]): List[HistoryDay] =
    days.sortBy(_.date)(using Ordering[String].reverse)

  /** A derived entry a post-processing job just wrote — same fold as a
    * completion pushed by the socket.
    */
  def adopt(generation: Generation): Unit = fold(generation)

  /** A generation whose record changed — its project. */
  private def replace(generation: Generation): Unit = store.put(generation)

  /** A generation that has just been recorded: an import, a derived entry, a
    * completion pushed by the socket. Its day shows it at once when it is
    * loaded; a day that is not loaded (or not yet listed) only needs the index
    * re-read, so that its count is right when it is opened, whose listing then
    * holds it like any other.
    */
  private def fold(generation: Generation): Unit = {
    // Never over what is held: the socket's pushes are the store's to take
    // (`GenerationStore.effects`), and a job's result may be an older copy.
    store.adopt(generation)
    GenerationStore.dayOf(generation).foreach { date =>
      if (!_loadedDays.now()(date) && !folded.contains(generation.id)) {
        folded += generation.id
        push(Command.LoadDays)
      }
    }
  }

  val effects: Modifier[HtmlElement] = Seq(
    cmdBus.events
      .collect { case Command.LoadDays => () }
      .flatMapSwitch(_ => configurationsFn(()).recoverToTry) --> Observer[
      Try[List[String]]
    ] {
      case Success(listing) => _configurations.set(listing)
      case Failure(err)     =>
        reportFailure("Listing the gallery's configurations", err)
    },
    cmdBus.events
      .collect { case Command.LoadDays => () }
      .flatMapSwitch(_ => daysFn(HistoryFilter.none).recoverToTry) --> Observer[
      Try[List[HistoryDay]]
    ] {
      case Success(listing) =>
        clearError()
        _days.set(byDateDescending(listing))
        _daysLoaded.set(true)
        // The service outlives the page: a day loaded on an earlier visit is
        // shown at once, then refreshed in place — no flash of nothing — and
        // one that has vanished is dropped.
        _loadedDays.now().foreach { date =>
          if (listing.exists(_.date == date)) push(Command.LoadDay(date))
          else _loadedDays.update(_ - date)
        }
      case Failure(err) => reportFailure("Listing the history", err)
    },
    cmdBus.events
      .collect { case Command.LoadDay(date) => date }
      .flatMapMerge { date =>
        _loadingDays.update(_ + date)
        dayFn(date).map(listing => (date, listing)).recoverToTry
      } --> Observer[Try[(String, List[Generation])]] {
      case Success((date, listing)) =>
        clearError()
        _loadingDays.update(_ - date)
        // The listing is all there is of the day.
        store.settle(
          g =>
            GenerationStore.recorded(g) &&
              GenerationStore.dayOf(g).contains(date),
          listing
        )
        _loadedDays.update(_ + date)
      case Failure(err) =>
        // The date is not recoverable from the failure; a retry re-marks it.
        _loadingDays.set(Set.empty)
        reportFailure("Loading a day of history", err)
    },
    // A generation named by a URL: the day it lives in is asked for, then
    // loaded like any other — so the detail opens on arrival instead of
    // waiting for the visitor to page back far enough to reach it.
    cmdBus.events
      .collect { case Command.LoadGeneration(generationId) => generationId }
      .filterNot(generationId =>
        generationsByDayNow.values.exists(_.exists(_.id == generationId))
      )
      .flatMapMerge(generationId => dayOfFn(generationId).recoverToTry) -->
      Observer[Try[Option[HistoryDay]]] {
        case Success(Some(day)) =>
          clearError()
          // The index may not have answered yet, or may not list a day added
          // since it did; the listing needs it to render the day at all.
          if (!_days.now().exists(_.date == day.date))
            _days.update(days => byDateDescending(day :: days))
          if (!_loadedDays.now()(day.date))
            push(Command.LoadDay(day.date))
        case Success(None) => clearError()
        case Failure(err)  =>
          reportFailure("Finding a generation in the history", err)
      },
    cmdBus.events
      .collect { case Command.Delete(date, generationId) =>
        (date, generationId)
      }
      .flatMapMerge((date, generationId) =>
        deleteFn((date, generationId))
          .map(deleted => (date, generationId, deleted))
          .recoverToTry
      ) --> Observer[Try[(String, String, Boolean)]] {
      case Success((date, generationId, true)) =>
        clearError()
        store.forget(List(generationId))
        // A day that is not loaded only has its count to keep right.
        if (!_loadedDays.now()(date))
          _days.update(_.flatMap { day =>
            if (day.date != date) Some(day)
            else if (day.count <= 1) None
            else Some(day.copy(count = day.count - 1))
          })
        evtBus.writer.onNext(Event.Deleted(generationId))
      case Success((_, generationId, false)) =>
        reportFailure(
          "Deleting the generation",
          s"nothing in the gallery belongs to '$generationId'."
        )
      case Failure(err) => reportFailure("Deleting the generation", err)
    },
    cmdBus.events
      .collect { case Command.Import(image) => image }
      .flatMapMerge(image => importFn(image).recoverToTry) --> Observer[
      Try[Generation]
    ] {
      case Success(generation) =>
        clearError()
        fold(generation)
        evtBus.writer.onNext(Event.Imported(generation))
      case Failure(err) => reportFailure("Importing an image", err)
    },
    cmdBus.events
      .collect { case Command.ImportVideo(file) => file }
      .flatMapMerge(file =>
        importVideoFn((file.name, file)).recoverToTry
      ) --> Observer[Try[Generation]] {
      case Success(generation) =>
        clearError()
        fold(generation)
        evtBus.writer.onNext(Event.Imported(generation))
      case Failure(err) => reportFailure("Importing a video", err)
    },
    cmdBus.events
      .collect { case Command.Move(generations, projectId) =>
        (generations.map(_.id).toSet, projectId, generations)
      }
      .flatMapMerge { (ids, projectId, generations) =>
        _moveState.set(HistoryService.MoveState.Moving(ids))
        moveFn(
          GenerationMove(generations.flatMap(GenerationReference.of), projectId)
        ).recoverToTry.map(result => (ids, projectId, result))
      } --> Observer[(Set[String], Option[String], Try[List[Generation]])] {
      case (ids, projectId, Success(moved)) =>
        clearError()
        moved.foreach(replace)
        _moveState.set(
          HistoryService.MoveState.Done(ids, projectId, moved.size)
        )
        evtBus.writer.onNext(Event.Moved(moved))
      case (ids, _, Failure(err)) =>
        _moveState.set(HistoryService.MoveState.Failed(ids))
        reportFailure("Moving to the project", err)
    },
    // Completions arrive by themselves: the socket pushes a session's list
    // whenever any of its generations change.
    statusSocket.generations --> Observer[Map[String, List[Generation]]](
      _.values.flatten
        // A free-play result is not recorded and lives under `outputs/scratch/`
        // (`specs/22-…`): folding it in would invent a day called "scratch".
        // Keeping it clears the flag, and then it folds like any other.
        .filter(GenerationStore.recorded)
        .foreach(fold)
    )
  )
}
