"""Canonical taxonomy of grammatical constructions (analysis/markup, not errors).

Single source of truth for learner-facing text: both detection layers emit only
a canonical construction id; the analyzer enriches it with `category`,
`explanation` and `example` from CONSTRUCTIONS. Model output never reaches the
user directly.

v2 candidates (causatives, used to / would habitual, gerund vs infinitive,
wish/subjunctive, ...) slot in as new entries — no structural changes needed.
"""

CATEGORY_TENSE = "tense"
CATEGORY_VOICE = "voice"
CATEGORY_CONDITIONAL = "conditional"
CATEGORY_MODAL = "modal"
CATEGORY_REPORTED_SPEECH = "reported_speech"
CATEGORY_RELATIVE_CLAUSE = "relative_clause"

CONSTRUCTIONS: dict[str, dict[str, str]] = {
    # ---- Tenses (12) ----
    "present_simple": {
        "category": CATEGORY_TENSE,
        "explanation": "Present Simple: habits, routines, facts and general truths.",
        "example": "She works in a hospital.",
    },
    "present_continuous": {
        "category": CATEGORY_TENSE,
        "explanation": "Present Continuous: actions happening now or around now, and fixed future arrangements.",
        "example": "She is working from home today.",
    },
    "present_perfect": {
        "category": CATEGORY_TENSE,
        "explanation": "Present Perfect: past actions with a result or relevance in the present; life experience.",
        "example": "She has visited Japan twice.",
    },
    "present_perfect_continuous": {
        "category": CATEGORY_TENSE,
        "explanation": "Present Perfect Continuous: an activity that started in the past and continues (or has just stopped), emphasising duration.",
        "example": "She has been working here for five years.",
    },
    "past_simple": {
        "category": CATEGORY_TENSE,
        "explanation": "Past Simple: completed actions at a definite time in the past.",
        "example": "She worked late last night.",
    },
    "past_continuous": {
        "category": CATEGORY_TENSE,
        "explanation": "Past Continuous: an action in progress at a specific moment in the past, often interrupted by another action.",
        "example": "She was working when I called.",
    },
    "past_perfect": {
        "category": CATEGORY_TENSE,
        "explanation": "Past Perfect: an action completed before another past action or time.",
        "example": "She had finished the report before the meeting started.",
    },
    "past_perfect_continuous": {
        "category": CATEGORY_TENSE,
        "explanation": "Past Perfect Continuous: an activity in progress up to a point in the past, emphasising duration.",
        "example": "She had been working for hours when the power went out.",
    },
    "future_simple": {
        "category": CATEGORY_TENSE,
        "explanation": "Future Simple (will): predictions, promises, spontaneous decisions.",
        "example": "She will call you tomorrow.",
    },
    "future_continuous": {
        "category": CATEGORY_TENSE,
        "explanation": "Future Continuous: an action that will be in progress at a specific time in the future.",
        "example": "She will be working at 9 a.m. tomorrow.",
    },
    "future_perfect": {
        "category": CATEGORY_TENSE,
        "explanation": "Future Perfect: an action that will be completed before a point in the future.",
        "example": "She will have finished by Friday.",
    },
    "future_perfect_continuous": {
        "category": CATEGORY_TENSE,
        "explanation": "Future Perfect Continuous: an activity continuing up to a point in the future, emphasising duration.",
        "example": "By June she will have been working here for ten years.",
    },
    # ---- Voice ----
    "passive_voice": {
        "category": CATEGORY_VOICE,
        "explanation": "Passive Voice: the subject receives the action (be + past participle); the doer is unknown, unimportant or introduced with 'by'.",
        "example": "The report was written by the intern.",
    },
    # ---- Conditionals ----
    "zero_conditional": {
        "category": CATEGORY_CONDITIONAL,
        "explanation": "Zero Conditional: general truths and rules — if/when + present, present.",
        "example": "If you heat water, it boils.",
    },
    "first_conditional": {
        "category": CATEGORY_CONDITIONAL,
        "explanation": "First Conditional: real, likely future situations — if + present, will + verb.",
        "example": "If it rains, we will stay home.",
    },
    "second_conditional": {
        "category": CATEGORY_CONDITIONAL,
        "explanation": "Second Conditional: unreal or unlikely present/future situations — if + past, would + verb.",
        "example": "If I were rich, I would travel the world.",
    },
    "third_conditional": {
        "category": CATEGORY_CONDITIONAL,
        "explanation": "Third Conditional: unreal past situations and their imagined results — if + past perfect, would have + past participle.",
        "example": "If she had studied, she would have passed.",
    },
    "mixed_conditional": {
        "category": CATEGORY_CONDITIONAL,
        "explanation": "Mixed Conditional: an unreal past condition with a present result (or vice versa) — if + past perfect, would + base verb.",
        "example": "If I had taken that job, I would be rich now.",
    },
    # ---- Modal functions ----
    "modal_ability": {
        "category": CATEGORY_MODAL,
        "explanation": "Modal of ability: can/could/be able to express what someone is or was able to do.",
        "example": "She can speak three languages.",
    },
    "modal_permission": {
        "category": CATEGORY_MODAL,
        "explanation": "Modal of permission: can/may/could used to ask for or give permission.",
        "example": "May I leave early today?",
    },
    "modal_possibility": {
        "category": CATEGORY_MODAL,
        "explanation": "Modal of possibility: may/might/could express that something is possible but not certain.",
        "example": "It might rain later.",
    },
    "modal_obligation": {
        "category": CATEGORY_MODAL,
        "explanation": "Modal of obligation: must/have to express necessity or a requirement.",
        "example": "You must submit the form by Friday.",
    },
    "modal_prohibition": {
        "category": CATEGORY_MODAL,
        "explanation": "Modal of prohibition: mustn't/can't express that something is not allowed.",
        "example": "You mustn't park here.",
    },
    "modal_deduction": {
        "category": CATEGORY_MODAL,
        "explanation": "Modal of deduction: must/can't/might express a logical conclusion from evidence.",
        "example": "That must be the postman at the door.",
    },
    "modal_advice": {
        "category": CATEGORY_MODAL,
        "explanation": "Modal of advice: should/ought to express recommendations.",
        "example": "You should see a doctor.",
    },
    # ---- Reported speech ----
    "reported_speech": {
        "category": CATEGORY_REPORTED_SPEECH,
        "explanation": "Reported Speech: reporting what someone said with a reporting verb and backshifted tense, instead of quoting directly.",
        "example": "He said he was feeling tired.",
    },
    # ---- Relative clauses ----
    "defining_relative_clause": {
        "category": CATEGORY_RELATIVE_CLAUSE,
        "explanation": "Defining Relative Clause: essential information identifying which person or thing is meant; no commas.",
        "example": "The man who called you is my brother.",
    },
    "non_defining_relative_clause": {
        "category": CATEGORY_RELATIVE_CLAUSE,
        "explanation": "Non-defining Relative Clause: extra, non-essential information, set off by commas.",
        "example": "My car, which is red, is very fast.",
    },
}
