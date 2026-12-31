"""Decide which reviews report a real food-safety incident.

A keyword alone is not enough: "mold" is also a baking mould, "allergy" is mostly people happy to have
found something they can eat, and "tastes like vomit" is an insult, not an illness. Every hit here
triggers a call within 24 hours, so each pattern describes something that happened to the customer.
"""

from __future__ import annotations

import re
from collections.abc import Callable

_I = re.IGNORECASE

_INCIDENTS: tuple[tuple[str, re.Pattern[str]], ...] = tuple((name, re.compile(p, _I)) for name, p in (
    ("mould", r"\b(?:mou?ld(?:y|ed)?|fungus|fungal)\b"),
    ("insect or pest", r"\b(?:insects?|bugs|worms?|maggots?|grubs?|larvae?|weevils?|cockroach(?:es)?|roach(?:es)?|"
                       r"rodents?|(?:mouse|rat) (?:droppings|hole)|dead (?:bug|fly|insect)|kee?d[ae])\b"),
    ("foreign object", r"\b(?:hair (?:in|inside|on)\b|foreign (?:object|body|matter|material)|"
                       r"(?:found|bit|swallowed|had|was|were)\b[^.]{0,30}(?:piece|shard|bit|chunk)s? of (?:glass|metal|plastic|wire|wood)\b)"),
    ("past its date", r"\b(?:expired|(?:dates?|dated) [^.]{0,20}(?:month|week|day|year)s? past|(?:shipped|sent|received|arrived|sold|were|was|are|is|bought|got|goods) (?:\w+ ){0,3}(?:past|after|beyond) (?:the |its |their |it's )?"
                      r"(?:expir\w+|best[- ](?:before|by)|sell[- ]by|use[- ]by)|out of date(?! box))\b"),
    ("illness", r"\b(?:food[- ]?poison\w*|vomit(?:ed|ing)|threw up|throwing up|diarrh?o?ea|"
                r"hospitali[sz]ed|(?:went|go|trip|rushed|taken|ended up|landed|was) (?:\w+ ){0,3}hospital|"
                r"(?:throat|lips?|tongue|face|mouth) (?:\w+ ){0,3}(?:swell|swelled|swollen|swelling)|"
                r"salmonella|(?:made|makes|making) (?:me|us|him|her|them|my \w+(?: \w+)?|everyone) "
                r"(?:\w+ )?(?:sick|ill|nauseous)|(?:got|get|getting|was|were|felt|feel|fell|come down|came down|became) (?:\w+ )?(?:ill|sick)\b)"),
    ("allergen", r"\b(?:allergic reaction|broke out in|allergic to something in|"
                 r"(?:missing|no|lacks?|lack of) (?:the )?allerg\w+ (?:info\w*|warning|label\w*)|"
                 r"allerg\w+ (?:info\w*|warning|label\w*) (?:is |was )?missing|(?:undeclared|unlabel+ed|hidden) allergen|consumer court|"
                 r"(?:not|no|isn't|wasn't|without)\b[^.]{0,40}(?:label|warning|mention|marking)[^.]{0,40}allerg|"
                 r"allerg\w+[^.]{0,40}(?:not|n't) (?:\w+ )?(?:listed|label+ed|mentioned|declared)|"
                 r"(?:contains?|has|had)\b[^.]{0,30}(?:not (?:listed|on the label)))"),
))

# Said about the sentence as a whole: nothing happened, it's hypothetical, or it's another meaning.
_NOT_AN_INCIDENT = re.compile(
    r"(?:\b(?:no|not|never|without|nor|zero|unless|almost|if|possible|perhaps|maybe)|n't)\s+(?:\w+\s+){0,3}?(?:mou?ld\w*|expired|insects?|bugs|worms?|sick|ill|"
    r"vomit\w*|out of date|hair|fungus|tainted|past)\b|"
    r"\b(?:can|could|will|would|may|might|won't|tends? to|going to|do|does|they|it|quickly|fast)\s+(?:\w+\s+)?mou?ld\b(?! on| in)|"
    r"\bif (?:you|it|they|left|not)\b[^.]{0,60}(?:mou?ld|expire|sick|ill\b)|"
    r"\b(?:ice|cake|silicone?|baking|candy|chocolate|jell\w+|popsicle|soap|these|the|this|of) mou?lds\b|"
    r"\bmou?ld(?:ed)? (?:\w+ )?(?:into|onto)|\b(?:freezer|pops?|popsicles?|heat|out of|the \W?\w+\W?) mou?ld(?:ing|s)?\b|"
    r"\b(?:had|when|which|with)\b[^.]{0,40}(?:diarrh?o?ea|vomiting)[^.]{0,80}(?:better|helped|relief)|"
    r"\bmou?ld(?:s|ing)?\s+(?:is|are|was|were)?\s*(?:easy|great|perfect|the (?:chocolate|clay|dough))|"
    r"\b(?:smell|tast|remind|look|like|flavou?r)\w*\s+(?:\w+\s+){0,4}(?:vomit\w*|mou?ld\w*)|"
    r"\bill mou?ld|\bmou?ld\w*\b[^.]{0,30}\b(?:in|after) (?:just )?(?:a couple|a few|two|\d) (?:of )?(?:days|weeks)|"
    r"\bafter (?:a couple|a few|two|three|\d) (?:of )?(?:days|weeks)\b[^.]{0,60}mou?ld|"
    r"\b(?:bed|snack|stomach|computer) bugs?|\b(?:eat|eating|like) (?:\w+ ){0,3}(?:bugs|insects|worms)|\bpart insect|"
    r"\b(?:near|verge of|verge|almost|nearly|pregnan\w+|periods?)\b[^.]{0,40}(?:throwing up|threw up|vomit\w*|sick|ill\b)|"
    r"\b(?:always|really|that|just|what) bugs\b|"
    r"\b(?:membership|coupon|warranty|offer|card|subscription|patent|contract)\b[^.]{0,30}expired|"
    r"\b(?:near|almost|nearly|before (?:it|they)|haven't|didn't|until (?:it|they)|so they|and they|then)[- ]+expired|"
    r"\b(?:got|am|was|getting|get|so|feel) sick (?:of|and tired|from the smell|to see)|"
    r"\b(?:when(?:ever)? (?:i|you|he|she|we)(?:'m| am| are| is| get| got| was| were| have| had)|"
    r"while (?:i|he|she)|morning|motion|starting to (?:get|feel)|helps?|helped|cured?|relie\w+|before|prevent\w*|"
    r"during pregnancy|already)\b[^.]{0,30}(?:sick|ill\b|vomit\w*|throwing up|threw up)|"
    r"\bchildren'?s hospital|\bat (?:the|a) hospital\b|\bworks? (?:in|at)\b[^.]{0,20}hospital",
    _I)

_SENTENCE = re.compile(r"(?<=[.!?])\s+|\s+(?:but|however|although)\s+", _I)


def incident(sentence: str) -> str | None:
    """The kind of incident a sentence reports, or None."""
    for name, pattern in _INCIDENTS:
        if pattern.search(sentence):
            # "Not expired" rules out the date, not the insect in the same sentence.
            rest = _NOT_AN_INCIDENT.sub(" ", sentence)
            if pattern.search(rest):
                return name
    return None


def review_incident(text: str, score: Callable[[str], float]) -> str | None:
    """First incident reported in a sentence that isn't praise."""
    for sentence in _SENTENCE.split(text):
        kind = incident(sentence)
        if kind and score(sentence) < 0.1:
            return kind
    return None
