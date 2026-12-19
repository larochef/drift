package drift.frontend.pages.gallery

import drift.frontend.gallery.GalleryFilterState
import drift.frontend.services.{HistoryService, ProjectService}

import com.raquo.laminar.api.L.*

/** What the gallery's toolbar is set to (`GalleryFilterState`), and the
  * configurations it offers.
  */
final class GalleryFilters(
    historyService: HistoryService,
    projectService: ProjectService,
    labels: GalleryLabels
) extends GalleryFilterState(projectService) {

  /** The configurations the gallery was made with — what the filter offers. */
  val configurationOptions: Signal[List[(String, String)]] =
    Signal
      .combine(
        historyService.configurations,
        historyService.generationsByDay,
        labels.labels
      )
      .map { (recorded, byDay, known) =>
        // A generation made since they were listed may be a configuration's first
        (recorded ++ byDay.values.flatten.map(_.runConfigurationId))
          // Imports have none, and "" is already "All configurations".
          .filter(_.nonEmpty)
          .distinct
          .map(id => id -> labels.labelOf(known, id))
          .sortBy(_._2)
      }
}
