package drift.frontend.assistant

import drift.frontend.components.Component
import drift.frontend.services.AssistantService

import com.raquo.laminar.api.L.*

/** How hard the model thinks before it answers, for a model whose chat template
  * takes a `reasoning_effort` (Qwen 4: xhigh, high, low, off): the level goes
  * with every message from then on. Shown only for such a model.
  */
class ReasoningEffortPicker(service: AssistantService) extends Component {

  /** The option standing for no choice: the template's own default. */
  private val TemplateDefault = ""

  lazy val element: HtmlElement = div(
    child <-- service.properties
      .map(_.map(_.reasoningEfforts).getOrElse(Nil))
      .distinct
      .map {
        case Nil    => emptyNode
        case levels =>
          div(
            cls := "field has-addons mb-0",
            title := "How hard the model thinks before it answers. Lower " +
              "levels answer sooner; in long agentic work they may take " +
              "more rounds.",
            div(
              cls := "control",
              span(cls := "button is-small is-static", "Thinking")
            ),
            div(
              cls := "control",
              div(
                cls := "select is-small",
                select(
                  option(
                    value := TemplateDefault,
                    selected <-- service.reasoningEffort.map(_.isEmpty),
                    "model default"
                  ),
                  levels.map(level =>
                    option(
                      value := level,
                      selected <-- service.reasoningEffort
                        .map(_.contains(level)),
                      level
                    )
                  ),
                  onChange.mapToValue --> (chosen =>
                    service.chooseReasoningEffort(
                      Option.unless(chosen == TemplateDefault)(chosen)
                    )
                  )
                )
              )
            )
          )
      }
  )
}
