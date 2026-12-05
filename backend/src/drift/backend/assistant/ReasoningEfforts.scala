package drift.backend.assistant

/** The levels of thinking a chat template takes as `reasoning_effort`: those it
  * checks the variable against (`reasoning_effort not in ('xhigh', 'high',
  * …)`), as Qwen 4's does before refusing any other. A template that reads the
  * variable without listing its values offers none here: drift cannot tell
  * which it takes.
  */
object ReasoningEfforts {

  private val Check = """reasoning_effort\s+not\s+in\s+[(\[]([^)\]]*)[)\]]""".r
  private val Quoted = """'([^']*)'|"([^"]*)"""".r

  def offered(template: String): List[String] =
    Check
      .findFirstMatchIn(template)
      .map(found =>
        Quoted
          .findAllMatchIn(found.group(1))
          .map(m => Option(m.group(1)).getOrElse(m.group(2)))
          .toList
          .distinct
      )
      .getOrElse(Nil)
}
