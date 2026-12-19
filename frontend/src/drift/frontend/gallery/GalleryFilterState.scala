package drift.frontend.gallery

import drift.frontend.services.ProjectService
import drift.shared.*

import com.raquo.laminar.api.L.*

/** What a view of the gallery is filtered by — the page's toolbar, the picker's
  * — and what follows from it: which generations are kept, and what to ask the
  * backend for.
  */
class GalleryFilterState(projectService: ProjectService) {

  val configurationFilter = Var("")
  val kindFilter = Var("")
  val searchVar = Var("")

  // Declared before `filter`, which reads it: a val referenced before its
  // own initialisation is null at bind.
  val projectFilter = Var("")

  /** NSFW projects' images stay out of the grid unless asked for, as NSFW
    * projects stay out of the projects list; the choice lasts for the view's
    * life.
    */
  val showNsfw = Var(false)

  /** The projects flagged NSFW. A generation carries its project, and so does
    * anything derived from it, so the flag reaches upscales and redraws too.
    */
  val nsfwProjectIds: Signal[Set[String]] =
    projectService.projects.map(_.filter(_.nsfw).map(_.id).toSet).distinct

  val filter: Signal[Generation => Boolean] = Signal
    .combine(
      configurationFilter.signal,
      kindFilter.signal,
      searchVar.signal,
      projectFilter.signal,
      showNsfw.signal,
      nsfwProjectIds
    )
    .map((configuration, kind, search, project, nsfwShown, nsfwProjects) =>
      GalleryFilter.matches(
        configuration,
        kind,
        search,
        project,
        nsfwShown,
        nsfwProjects
      )
    )

  /** The same filters as the backend takes them, to say which days hold
    * something they keep. NSFW projects kept out count as a filter only when
    * there are some.
    */
  val asked: Signal[HistoryFilter] = Signal
    .combine(
      configurationFilter.signal,
      kindFilter.signal,
      searchVar.signal,
      projectFilter.signal,
      showNsfw.signal,
      nsfwProjectIds
    )
    .map((configuration, kind, search, project, nsfwShown, nsfwProjects) =>
      HistoryFilter(
        configuration = Some(configuration).filter(_.nonEmpty),
        kind = Some(kind).filter(_.nonEmpty),
        media = None,
        search = Some(search.trim).filter(_.nonEmpty),
        project = Some(project).filter(_.nonEmpty),
        hideNsfw = !nsfwShown && nsfwProjects.nonEmpty
      )
    )
    .distinct

  /** Every filter back to showing all, on `project` when one is given — with
    * its entries shown when it is an NSFW one.
    */
  def reset(project: String, nsfw: Boolean): Unit = {
    projectFilter.set(project)
    configurationFilter.set("")
    kindFilter.set("")
    searchVar.set("")
    showNsfw.set(nsfw)
  }
}
