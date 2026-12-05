package drift.backend.assistant

import utest.*

object ReasoningEffortsTests extends TestSuite {

  val tests = Tests {
    test("the levels a template checks reasoning_effort against, in order") {
      // Qwen 4's template, its check verbatim
      val qwen4 =
        """{%- set reasoning_effort = reasoning_effort | default(none) -%}
          |{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}
          |    {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) -}}
          |{%- endif -%}""".stripMargin
      assert(
        ReasoningEfforts.offered(qwen4) == List("xhigh", "high", "low", "off")
      )
      assert(
        ReasoningEfforts.offered(
          """{% if reasoning_effort not in ["low", "medium", "high"] %}"""
        ) == List("low", "medium", "high")
      )
    }
    test("none from a template that reads the variable without listing it") {
      assert(
        ReasoningEfforts.offered(
          "{{- 'Reasoning: ' + reasoning_effort if reasoning_effort is defined else 'medium' }}"
        ) == Nil
      )
      assert(ReasoningEfforts.offered("{{ messages }}") == Nil)
    }
  }
}
