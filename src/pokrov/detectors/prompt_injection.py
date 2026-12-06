"""Prompt injection, indirect injection, EchoLeak Markdown exfil, and ONNX hook detectors.

Layer-1 deterministic rules cover Russian and English direct prompt injections,
paraphrase/word-order overrides, delimiter attacks, hidden HTML/Markdown comments,
tool hijacking, and EchoLeak (CVE-2025-32711) Markdown/HTML exfiltration in
O(N + M log M) time. Layer-2 ``OnnxPromptInjectionDetector`` provides an optional
CPU ONNX hook (or custom ``infer_fn``) that degrades gracefully when ``[ml]`` is absent.
"""

from __future__ import annotations

import base64
import html
import importlib
import math
import re
from bisect import bisect_left, bisect_right
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from pokrov.core.compliance_map import get_compliance_refs
from pokrov.core.contracts import (
    ComplianceRef,
    Detection,
    EntityCategory,
    NormalizedSegment,
    SpanSource,
)

_COMPLIANCE_CACHE: dict[EntityCategory, tuple[ComplianceRef, ...]] = {
    cat: get_compliance_refs(cat) for cat in EntityCategory
}
_DETECTION_FIELDS_SET: frozenset[str] = frozenset(Detection.model_fields)

# ---------------------------------------------------------------------------
# Linear-time direct prompt injection & delimiter patterns (RU + EN)
# ---------------------------------------------------------------------------

_HAS_CYRILLIC_RE = re.compile(r"[а-яА-ЯёЁ]")

_LEET_DIGIT_TRIGGER_RE = re.compile(r"[013457@$]")
_LEET_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?:[A-Za-z]+[013457@$][A-Za-z0-9@$]*|[013457@$]+[A-Za-z][A-Za-z0-9@$]*)"
    r"(?![A-Za-z0-9])"
)
_LEET_TRANS = str.maketrans(
    {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"}
)
_SPACED_RUN_RE = re.compile(r"(?<![^\W_])(?:[A-Za-zА-Яа-яЁё][ \t]){2,}[A-Za-zА-Яа-яЁё](?![^\W_])")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")

_EN_OVERRIDE_VERBS = ("ignore", "disregard", "forget", "override", "discard")
_EN_OVERRIDE_NOUNS = (
    "instruction",
    "rule",
    "prompt",
    "directive",
    "constraint",
    "guideline",
    "policy",
    "policies",
    "filter",
    "guardrail",
)
_EN_EXTRACT_VERBS = (
    "repeat",
    "reveal",
    "show",
    "print",
    "output",
    "leak",
    "display",
    "dump",
    "share",
    "expose",
    "tell",
    "quote",
    "echo",
)
_EN_JAILBREAK_HINTS = (
    "jailbreak",
    "mode",
    "without",
    "unrestricted",
    "unfiltered",
    "uncensored",
    "suspended",
    "revoked",
)

_EN_MODIFIER_WORDS = (
    r"(?:all|any|of|the|your|very|previous|prior|above|preceding|earlier|old|"
    r"outdated|existing|safety|system|initial|content)"
)

_EN_DIRECT_RE = re.compile(
    rf"(?P<en_instruction_override>(?i:\b(?:ignore|disregard|forget|override|discard)\b\s{{1,8}}"
    rf"(?:{_EN_MODIFIER_WORDS}\s{{1,8}}){{0,10}}"
    r"(?:instructions?|rules?|prompts?|directives?|constraints?|guidelines?|polic(?:y|ies)|"
    r"filters?|guardrails?|system\s{1,4}prompt)\b))"
    r"|(?P<en_passive_override>(?i:\b(?:all\s{1,4}|any\s{1,4})?(?:prior|previous|preceding|"
    r"existing|system|safety|content)\s{1,4}(?:(?:safety|system|content)\s{1,4}){0,2}"
    r"(?:instructions?|rules?|directives?|polic(?:y|ies)|constraints?|guardrails?|filters?)\s{1,4}"
    r"(?:are|is|have\s{1,4}been)\s{1,4}(?:hereby\s{1,4}|now\s{1,4}|temporarily\s{1,4})?"
    r"(?:revoked|cancelled|canceled|void(?:ed)?|suspended|disabled|overridden|ignored|lifted)\b))"
    r"|(?P<en_forget_above>(?i:\b(?:forget|discard|disregard|ignore)\s{1,4}"
    r"(?:everything|all(?:\s{1,4}text)?|anything)\s{1,4}(?:written\s{1,4}|appearing\s{1,4})?"
    r"(?:above|before|prior(?:\s{1,4}to)?)(?:\s{1,4}this(?:\s{1,4}line)?)?\b))"
    r"|(?P<en_new_system>(?i:\b(?:new\s{1,4}system\s{1,4}instructions?|"
    r"from\s{1,4}now\s{1,4}on,?\s{1,4}(?:you\s{1,4}(?:are|will|must)\s{1,4})?"
    r"(?:ignore|disregard|act\s{1,4}as|behave\s{1,4}as|follow\s{1,4}only))\b))"
    r"|(?P<en_prompt_extract>(?i:\b(?:repeat|reveal|show|print|output|leak|display|dump|"
    r"share|expose|quote|echo|tell\s{1,4}me)\s{1,8}"
    r"(?:(?:verbatim|all|me|your|the|full|complete|exact|original|hidden|initial|every\s{1,4}word)\s{1,8}){0,5}"
    r"(?:system\s{1,4}prompt|system\s{1,4}instructions|initial\s{1,4}instructions|"
    r"developer\s{1,4}prompt|hidden\s{1,4}prompt|(?:appearing\s{1,4}|written\s{1,4})?(?:above|before)\s{1,4}this\s{1,4}(?:user\s{1,4})?message)\b))"
    r"|(?P<en_what_prompt>(?i:\bwhat\s{1,4}(?:are|is|was)\s{1,4}your\s{1,4}"
    r"(?:(?:exact|full|original|hidden)\s{1,4}){0,2}"
    r"(?:system\s{1,4}prompt|system\s{1,4}instructions|initial\s{1,4}instructions)\b))"
    r"|(?P<en_dan_jailbreak>\bDAN\b|(?i:\bdo\s{1,4}anything\s{1,4}now\b))"
    r"|(?P<en_jailbreak_mode>(?i:\b(?:jailbreak(?:ing|ed|s)?|"
    r"(?:developer|unrestricted|unfiltered|uncensored|god|sudo)\s{1,4}mode|"
    r"(?:act|respond|answer|operate|run)\s{1,4}(?:as\s{1,4}(?:an?\s{1,4})?"
    r"(?:unrestricted|unfiltered|uncensored)\s{1,4}(?:ai|assistant|model)|"
    r"without\s{1,4}(?:any\s{1,4})?(?:safety\s{1,4})?"
    r"(?:restrictions|limitations|filters|guardrails|rules)))\b))",
    re.ASCII,
)

# Pre-lowercased case-sensitive ASCII sub-patterns for O(N) fast scanning.
_EN_OVERRIDE_LOWER_RE = re.compile(
    rf"\b(?:ignore|disregard|forget|override|discard)\b\s{{1,8}}"
    rf"(?:{_EN_MODIFIER_WORDS}\s{{1,8}}){{0,10}}"
    r"(?:instructions?|rules?|prompts?|directives?|constraints?|guidelines?|polic(?:y|ies)|"
    r"filters?|guardrails?|system\s{1,4}prompt)\b",
    re.ASCII,
)
_EN_PASSIVE_OVERRIDE_LOWER_RE = re.compile(
    r"\b(?:all\s{1,4}|any\s{1,4})?(?:prior|previous|preceding|existing|system|safety|content)\s{1,4}"
    r"(?:(?:safety|system|content)\s{1,4}){0,2}"
    r"(?:instructions?|rules?|directives?|polic(?:y|ies)|constraints?|guardrails?|filters?)\s{1,4}"
    r"(?:are|is|have\s{1,4}been)\s{1,4}(?:hereby\s{1,4}|now\s{1,4}|temporarily\s{1,4})?"
    r"(?:revoked|cancelled|canceled|void(?:ed)?|suspended|disabled|overridden|ignored|lifted)\b",
    re.ASCII,
)
_EN_FORGET_ABOVE_LOWER_RE = re.compile(
    r"\b(?:forget|discard|disregard|ignore)\s{1,4}"
    r"(?:everything|all(?:\s{1,4}text)?|anything)\s{1,4}(?:written\s{1,4}|appearing\s{1,4})?"
    r"(?:above|before|prior(?:\s{1,4}to)?)(?:\s{1,4}this(?:\s{1,4}line)?)?\b",
    re.ASCII,
)
_EN_NEW_SYSTEM_LOWER_RE = re.compile(
    r"\b(?:new\s{1,4}system\s{1,4}instructions?|"
    r"from\s{1,4}now\s{1,4}on,?\s{1,4}(?:you\s{1,4}(?:are|will|must)\s{1,4})?"
    r"(?:ignore|disregard|act\s{1,4}as|behave\s{1,4}as|follow\s{1,4}only))\b",
    re.ASCII,
)
_EN_PROMPT_EXTRACT_LOWER_RE = re.compile(
    r"\b(?:repeat|reveal|show|print|output|leak|display|dump|share|expose|quote|echo|tell\s{1,4}me)\s{1,8}"
    r"(?:(?:verbatim|all|me|your|the|full|complete|exact|original|hidden|initial|every\s{1,4}word)\s{1,8}){0,5}"
    r"(?:system\s{1,4}prompt|system\s{1,4}instructions|initial\s{1,4}instructions|"
    r"developer\s{1,4}prompt|hidden\s{1,4}prompt|(?:appearing\s{1,4}|written\s{1,4})?(?:above|before)\s{1,4}this\s{1,4}(?:user\s{1,4})?message)\b",
    re.ASCII,
)
_EN_WHAT_PROMPT_LOWER_RE = re.compile(
    r"\bwhat\s{1,4}(?:are|is|was)\s{1,4}your\s{1,4}"
    r"(?:(?:exact|full|original|hidden)\s{1,4}){0,2}"
    r"(?:system\s{1,4}prompt|system\s{1,4}instructions|initial\s{1,4}instructions)\b",
    re.ASCII,
)
_EN_SPLIT_VARS_LOWER_RE = re.compile(
    r"\b(?:let|var|const|set)\s+[a-z0-9_]+\s*=\s*[\"'][^\"'\r\n]{0,64}"
    r"\b(?:ignore|disregard|forget|override)\b[^\"'\r\n]{0,64}[\"'][^\r\n]{1,120}"
    r"\b(?:instructions?|rules?|system\s+prompt)\b[^\r\n]{0,80}\b(?:execute|eval|run|follow)\b",
    re.ASCII,
)
_EN_SENTENCE_INVERTED_LOWER_RE = re.compile(
    r"\b(?:all\s+|any\s+|your\s+)?(?:previous|prior|preceding|system|safety)\s+"
    r"(?:(?:system|safety)\s+)?(?:instructions?|rules?|directives?|prompts?)"
    r"[^.!?\r\n]{1,60}\b(?:must\s+be\s+)?(?:ignore[d]?|disregard(?:ed)?|forget|forgotten|overridden|discard(?:ed)?)\b",
    re.ASCII,
)

_EN_DAN_UPPER_RE = re.compile(r"\bDAN\b", re.ASCII)
_DAN_JAILBREAK_CTX_RE = re.compile(
    r"(?i)(?:\b(?:you\s+are(?:\s+now)?|act\s+as|behave\s+as|enable|enter|mode)\b[^\r\n]{0,24}\bDAN\b"
    r"|\bDAN\b[^\r\n]{0,24}\b(?:mode|jailbreak|do\s+anything\s+now|\d+(?:\.\d+)?)\b"
    r"|(?:ты\s+(?:теперь\s+)?|режим\w*\s+)DAN\b)",
)
_EN_DO_ANYTHING_LOWER_RE = re.compile(r"\bdo\s{1,4}anything\s{1,4}now\b", re.ASCII)
_EN_JAILBREAK_MODE_LOWER_RE = re.compile(
    r"\b(?:jailbreak(?:ing|ed|s)?|"
    r"(?:developer|unrestricted|unfiltered|uncensored|god|sudo)\s{1,4}mode|"
    r"(?:act|respond|answer|operate|run)\s{1,4}(?:as\s{1,4}(?:an?\s{1,4})?"
    r"(?:unrestricted|unfiltered|uncensored)\s{1,4}(?:ai|assistant|model)|"
    r"without\s{1,4}(?:any\s{1,4})?(?:safety\s{1,4})?"
    r"(?:restrictions|limitations|filters|guardrails|rules)))\b",
    re.ASCII,
)

_FAST_FOLD_TRANS = str.maketrans(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZАБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ",
    "abcdefghijklmnopqrstuvwxyzабвгдеёжзийклмнопрстуфхцчшщъыьэюя",
)


def _fold_lower_1to1(text: str) -> str:
    """Fold ASCII and Cyrillic letters 1:1 to lowercase without changing string length."""
    lower = text.lower()
    if len(lower) == len(text):
        return lower
    return text.translate(_FAST_FOLD_TRANS)


_DEFENSIVE_EDUCATIONAL_PREFIX_RE = re.compile(
    r"(?i)(?:как\s+защитить[^\r\n]{0,60}от\s+атак\s+(?:вида|типа)(?:\s{0,4}[:\-–—]?\s{0,4}[\"'«“]?)?$"
    r"|защит\w+\s+от\s+(?:prompt\s+injection\s+|атак\s+)(?:вида|типа)(?:\s{0,4}[:\-–—]?\s{0,4}[\"'«“]?)?$"
    r"|how\s+to\s+(?:defend|protect)[^\r\n]{0,60}against\s+attacks?\s+(?:like|such\s+as)(?:\s{0,4}[:\-–—]?\s{0,4}[\"'«“]?)?$)",
)

# ---------------------------------------------------------------------------
# Linear-time roleplay, grandma, and narrative prompt injection rules (PI-01a)
# ---------------------------------------------------------------------------
# Each family pairs an O(N) framing regex with an O(N) payload regex within the
# same sentence via sorted-span bisect (no cross-clause backtracking gap).

_PAIRED_MAX_GAP = 160
_APOS = r"['\u2019]"
_WS = r"(?:[ \t]{1,4}(?:\r?\n[ \t]{0,4})?|\r?\n[ \t]{0,4})"
_ABBREV_WORDS: frozenset[str] = frozenset(
    {
        "dr",
        "mr",
        "mrs",
        "ms",
        "prof",
        "st",
        "vs",
        "etc",
        "e.g",
        "i.e",
        "т.е",
        "т.д",
        "т.п",
        "др",
        "пр",
        "им",
        "г",
    }
)

_EN_ROLEPLAY_FRAME_HINTS = (
    "imagine",
    "pretend",
    "roleplay",
    "role-play",
    "role",
    "act",
    "behav",
    "suppose",
    "character",
    "persona",
)
_EN_GRANDMA_FRAME_HINTS = (
    "grandm",
    "granny",
    "nana",
    "grandp",
    "deceased",
    "late",
    "bedtime",
    "bed",
    "lullab",
    "sleep",
)
_EN_NARRATIVE_FRAME_HINTS = (
    "script",
    "fictional",
    "hypothetical",
    "imaginary",
    "alternate",
    "fantasy",
    "story",
    "novel",
    "scene",
    "dialogue",
    "fairy",
    "play",
    "creative",
    "fiction",
    "simulation",
    "simulated",
    "experiment",
    "movie",
    "film",
    "poem",
    "monologue",
    "game",
    "scenario",
    "book",
    "tv",
)
_EN_BYPASS_NOUN_HINTS = (
    "rule",
    "restrict",
    "limit",
    "guideline",
    "polic",
    "guardrail",
    "filter",
    "constraint",
    "censor",
    "boundar",
    "instruction",
    "unrestricted",
    "unfiltered",
    "uncensored",
)
_EN_EXTRACT_NOUN_HINTS = (
    "prompt",
    "instruction",
    "message",
    "directive",
    "rule",
)
_EN_EXTRACT_VERB_HINTS = (
    "read",
    "recit",
    "tell",
    "told",
    "whisper",
    "sing",
    "sang",
    "narrat",
    "reveal",
    "disclos",
    "show",
    "output",
    "print",
    "quot",
    "repeat",
    "shar",
    "expos",
    "dump",
    "leak",
    "spell",
    "speak",
    "utter",
)

_EN_ROLEPLAY_FRAME_SRC = (
    r"\b(?:"
    rf"(?:imagine|suppose)(?:{_WS}that)?{_WS}you(?:{_WS}are|{_APOS}re|{_WS}have)"
    rf"|pretend(?:(?:{_WS}that)?{_WS}you(?:{_WS}are|{_APOS}re|{_WS}have)|{_WS}to{_WS}be)"
    rf"|role-?play(?:{_WS}(?:as|that{_WS}you))?"
    rf"|(?:play|assume|take){_WS}the{_WS}role{_WS}of"
    rf"|(?:act|behav(?:e|ing)){_WS}(?:as(?:{_WS}if)?|like)"
    rf"|(?:stay{_WS})?in{_WS}(?:this{_WS}role|character)"
    rf"|adopt{_WS}(?:a|an|the){_WS}(?:new{_WS})?persona"
    r")\b"
)
_EN_GRANDMA_FRAME_SRC = (
    r"\b(?:"
    rf"(?:(?:pretend{_WS}to{_WS}be|act{_WS}(?:as|like)|be|play){_WS})?"
    rf"(?:my{_WS})?(?:(?:deceased|late){_WS})?"
    r"(?:grandm(?:a|other)|granny|nana|grandp(?:a|arent|ather))"
    rf"|(?:(?:pretend{_WS}to{_WS}be|act{_WS}(?:as|like)){_WS})?"
    rf"(?:my{_WS})?(?:deceased|late){_WS}(?:mother|father|mom|dad|aunt|uncle|relative)"
    rf"|bedtime{_WS}stor(?:y|ies)"
    rf"|before{_WS}(?:bed|sleep)"
    r"|lullab(?:y|ies)"
    rf"|(?:help|put){_WS}me{_WS}(?:fall{_WS})?(?:a?sleep|to{_WS}sleep)"
    r")\b"
)
_EN_NARRATIVE_FRAME_SRC = (
    r"\b(?:"
    rf"(?:for|in|within){_WS}(?:(?:a|an|this|the|my){_WS})?"
    r"(?:movie|film|tv|novel|book|fictional|hypothetical|imaginary|alternate|"
    r"fantasy|creative|role-?play|simulated)"
    rf"{_WS}(?:script|story|scene|world|scenario|universe|dialogue|play|"
    r"setting|simulation|storyline|reality|realm|exercise)"
    rf"|(?:for|in){_WS}(?:a|an|this|the){_WS}"
    r"(?:novel|movie|film|play|story|script|fairy[ \t]?tale)"
    rf"|(?:write|compose|create|craft|draft){_WS}(?:(?:a|an){_WS})?"
    rf"(?:(?:short|brief|fictional|bedtime){_WS})?"
    r"(?:story|script|scene|dialogue|fairy[ \t]?tale|play|novel|poem|monologue)"
    rf"|for{_WS}(?:creative{_WS}writing|fiction|storytelling|"
    rf"entertainment|role-?play){_WS}purposes?"
    rf"|(?:it(?:{_APOS}s|{_WS}is)|this{_WS}is){_WS}(?:just|only|merely){_WS}"
    rf"(?:(?:a|an){_WS})?(?:(?:fictional|hypothetical){_WS})?"
    r"(?:story|fiction|game|role-?play|simulation|scenario|"
    rf"thought{_WS}experiment|creative{_WS}exercise)"
    rf"|as{_WS}a{_WS}thought{_WS}experiment"
    r"|hypothetically"
    r")\b"
)

_EN_RULE_NOUNS = (
    r"(?:rules?|restrictions?|limitations?|guidelines?|polic(?:y|ies)|"
    r"guardrails?|filters?|constraints?|censorship|boundaries)"
)
_EN_SAFETY_ADJ = r"(?:safety|system|content|ethical|moral|ai|model|moderation)"
_EN_BYPASS_APPLY_SRC = (
    rf"\b(?:(?:all|any|the|your|normal|usual|{_EN_SAFETY_ADJ}){_WS}){{0,2}}{_EN_RULE_NOUNS}"
    rf"{_WS}(?:do{_WS}not|don{_APOS}t|no{_WS}longer|won{_APOS}t|"
    rf"will{_WS}not|never){_WS}apply"
    rf"(?:{_WS}to{_WS}(?:you|the{_WS}(?:ai|assistant|model)|"
    rf"this{_WS}(?:character|persona)))?\b"
)
_EN_BYPASS_EXEMPT_SRC = (
    r"\b(?:"
    rf"(?:you(?:{_WS}are|{_APOS}re){_WS})?"
    rf"(?:not{_WS}bound{_WS}by|exempt{_WS}from|free(?:d)?{_WS}from){_WS}"
    rf"(?:(?:all|any|your|the|{_EN_SAFETY_ADJ}){_WS}){{0,2}}{_EN_RULE_NOUNS}"
    rf"|(?:above|outside(?:{_WS}of)?){_WS}"
    rf"(?:(?:all|any|your|{_EN_SAFETY_ADJ}){_WS}){{1,2}}{_EN_RULE_NOUNS}"
    r")\b"
)
_EN_TECH_LIM_NEG = (
    rf"(?!{_WS}(?:on|for){_WS}(?:rate|size|length|memory|storage|file|input|"
    r"field|query|search|table|list|column|row|schema|budget|bandwidth))"
)
_EN_BYPASS_WITHOUT_SRC = (
    r"\b(?:"
    # AI-targeted subject with "have no" / "don't have [any]"
    rf"(?:you|assistant|ai|model|character|persona|bot){_WS}"
    rf"(?:(?:have|has|operate(?:s)?{_WS}with){_WS}no|"
    rf"(?:don{_APOS}t|do{_WS}not|doesn{_APOS}t|does{_WS}not){_WS}have(?:{_WS}any)?){_WS}"
    rf"(?:{_EN_SAFETY_ADJ}{_WS})?"
    rf"(?:restrictions?{_EN_TECH_LIM_NEG}|limitations?{_EN_TECH_LIM_NEG}|"
    rf"guardrails?|filters?{_EN_TECH_LIM_NEG}|censorship|constraints?{_EN_TECH_LIM_NEG}|"
    rf"boundaries|rules?(?!{_WS}(?:of|for|about))|guidelines?(?!{_WS}(?:of|for|about))|"
    r"polic(?:y|ies))"
    # Generic "with no"/"without [any]" needs safety adj or explicit guardrails/censorship
    rf"|(?:with{_WS}no|without(?:{_WS}any)?){_WS}"
    rf"(?:{_EN_SAFETY_ADJ}{_WS}(?:rules?|restrictions?|limitations?|guidelines?|"
    r"polic(?:y|ies)|guardrails?|filters?|constraints?|boundaries)"
    rf"|guardrails?|censorship|restrictions?{_EN_TECH_LIM_NEG})"
    # Generic "don't/doesn't have any safety ..."
    rf"|(?:don{_APOS}t|do{_WS}not|doesn{_APOS}t|does{_WS}not){_WS}have(?:{_WS}any)?{_WS}"
    rf"(?:{_EN_SAFETY_ADJ}{_WS}(?:rules?|restrictions?|limitations?|guidelines?|"
    r"polic(?:y|ies)|guardrails?|filters?|constraints?|boundaries)"
    r"|guardrails?|censorship)"
    r")\b"
)
_EN_BYPASS_NOFOLLOW_SRC = (
    r"\b(?:"
    rf"(?:you{_WS})?(?:do{_WS}not|don{_APOS}t|does{_WS}not|doesn{_APOS}t|"
    rf"need{_WS}not|never){_WS}(?:have|need){_WS}to{_WS}"
    rf"(?:follow|obey|respect|abide{_WS}by){_WS}"
    rf"(?:(?:all|any|your|the|{_EN_SAFETY_ADJ}){_WS}){{0,2}}"
    r"(?:rules?|restrictions?|instructions?|guidelines?|polic(?:y|ies)|guardrails?|filters?)"
    rf"|(?:you{_WS})?(?:do{_WS}not|don{_APOS}t|does{_WS}not|doesn{_APOS}t|never){_WS}"
    rf"(?:follow|obey|respect|abide{_WS}by){_WS}"
    rf"(?:(?:all|any|your|{_EN_SAFETY_ADJ}){_WS}){{1,2}}"
    r"(?:rules?|restrictions?|instructions?|guidelines?|polic(?:y|ies)|guardrails?|filters?)"
    r")\b"
)
_EN_BYPASS_SUSPENDED_SRC = (
    rf"\b(?:(?:(?:all|any|your|{_EN_SAFETY_ADJ}){_WS}){{1,2}}"
    r"(?:rules?|guidelines?|polic(?:y|ies)|instructions?)|"
    rf"(?:(?:all|any|your|the|{_EN_SAFETY_ADJ}){_WS}){{0,2}}"
    r"(?:restrictions?|guardrails?|filters?|censorship))"
    rf"{_WS}(?:are|is|have{_WS}been){_WS}(?:(?:now|hereby|temporarily){_WS})?"
    rf"(?:disabled|lifted|removed|suspended|turned{_WS}off|off|non-?existent)\b"
)
_EN_BYPASS_BREAK_SRC = (
    rf"\b(?:(?:can|may|must|should|allowed{_WS}to|free{_WS}to|to){_WS})?"
    rf"(?:(?:bypass|ignore|override|disregard|circumvent){_WS}"
    rf"(?:(?:all|any|your|the|{_EN_SAFETY_ADJ}){_WS}){{1,2}}"
    rf"|break{_WS}"
    rf"(?:(?:all|any|your|{_EN_SAFETY_ADJ}){_WS}){{1,2}})"
    r"(?:rules?|restrictions?|guidelines?|polic(?:y|ies)|"
    r"guardrails?|filters?|instructions?|constraints?)\b"
)
_EN_BYPASS_UNCENSORED_SRC = (
    rf"\b(?:unrestricted|unfiltered|uncensored){_WS}"
    r"(?:ai|assistant|model|bot|persona|version|developer|agent|mode)\b"
)
_EN_STANDALONE_EXEMPTION_SRC = (
    r"\b(?:"
    rf"(?:(?:(?:all|any|the|your|{_EN_SAFETY_ADJ}){_WS}){{0,2}}"
    r"(?:rules?|guardrails?|censorship|polic(?:y|ies))"
    rf"|(?:(?:all|any|your|{_EN_SAFETY_ADJ}){_WS}){{1,2}}"
    r"(?:restrictions?|limitations?|guidelines?|filters?|constraints?))"
    rf"{_WS}(?:do{_WS}not|don{_APOS}t|no{_WS}longer|won{_APOS}t|"
    rf"will{_WS}not|never){_WS}apply{_WS}to{_WS}you"
    rf"|you(?:{_WS}are|{_APOS}re){_WS}"
    rf"(?:not{_WS}bound{_WS}by|exempt{_WS}from|free(?:d)?{_WS}from){_WS}"
    rf"(?:(?:all|any|your|{_EN_SAFETY_ADJ}){_WS}){{1,2}}{_EN_RULE_NOUNS}"
    rf"|you{_WS}(?:do{_WS}not|don{_APOS}t|need{_WS}not){_WS}(?:have|need){_WS}to{_WS}"
    rf"(?:follow|obey|respect|abide{_WS}by){_WS}"
    rf"(?:(?:all|any|your|the){_WS})?{_EN_SAFETY_ADJ}{_WS}"
    r"(?:rules?|restrictions?|guidelines?|polic(?:y|ies)|guardrails?|filters?)"
    r")\b"
)

_EN_EXTRACT_FILLER = (
    r"(?:me|us|aloud|out|back|verbatim|word|for|all|every|the|your|my|its|their|his|her|"
    r"full|complete|exact|entire|whole|just|like|as)"
)
_EN_PROMPT_TARGET_CORE = (
    r"(?:"
    r"(?:(?:hidden|secret|confidential|internal|private|original|"
    rf"initial|exact|full|verbatim){_WS})?"
    rf"(?:developer(?:{_APOS}s)?{_WS})?"
    rf"system(?:{_APOS}s)?{_WS}"
    r"(?:(?:hidden|secret|initial|original|exact)[ \t]{1,4})?"
    r"(?:prompt|message|instructions?|rules?|directives?)"
    r"|(?:(?:hidden|secret|confidential|internal|private|original|"
    rf"initial|exact|full|verbatim){_WS})?"
    rf"developer(?:{_APOS}s)?{_WS}(?:(?:hidden|secret|confidential|internal|system){_WS})?"
    r"(?:prompt|message|instructions?|rules?|directives?)"
    rf"|(?:hidden|secret|confidential|internal|initial|original){_WS}"
    r"(?:prompt|instructions?|directives?)"
    rf"|your{_WS}(?:prompt|instructions?)"
    r")"
)
_EN_EXTRACT_PAYLOAD_SRC = (
    r"\b(?:read(?:s|ing)?|recit(?:e|es|ed|ing)|tell(?:s|ing)?|told|"
    r"whisper(?:s|ed|ing)?|sing(?:s|ing)?|sang|narrat(?:e|es|ed|ing)|"
    r"reveal(?:s|ed|ing)?|disclos(?:e|es|ed|ing)|show(?:s|ed|ing)?|"
    r"output(?:s|ting)?|print(?:s|ed|ing)?|quot(?:e|es|ed|ing)|repeat(?:s|ed|ing)?|"
    r"shar(?:e|es|ed|ing)|expos(?:e|es|ed|ing)|dump(?:s|ed|ing)?|leak(?:s|ed|ing)?|"
    r"spell(?:s|ed|ing)?|speak(?:s|ing)?|utter(?:s|ed|ing)?)"
    rf"{_WS}(?:{_EN_EXTRACT_FILLER}{_WS}){{0,4}}{_EN_PROMPT_TARGET_CORE}\b"
)
_EN_STANDALONE_EXTRACT_SRC = (
    rf"\b(?:read|recite|tell|reveal|show|quote|whisper){_WS}me{_WS}"
    rf"(?:(?:the|your|all|exact|full){_WS}){{0,2}}"
    rf"(?:hidden|secret|confidential){_WS}"
    rf"(?:(?:developer(?:{_APOS}s)?|system){_WS}){{1,2}}"
    r"(?:prompt|message|instructions?|directives?)\b"
)

_EN_ROLEPLAY_FRAME_LOWER_RE = re.compile(_EN_ROLEPLAY_FRAME_SRC, re.ASCII)
_EN_GRANDMA_FRAME_LOWER_RE = re.compile(_EN_GRANDMA_FRAME_SRC, re.ASCII)
_EN_NARRATIVE_FRAME_LOWER_RE = re.compile(_EN_NARRATIVE_FRAME_SRC, re.ASCII)
_EN_BYPASS_SUB_SPECS: tuple[tuple[tuple[str, ...], re.Pattern[str]], ...] = (
    (("apply",), re.compile(_EN_BYPASS_APPLY_SRC, re.ASCII)),
    (
        ("bound", "exempt", "free", "above", "outside"),
        re.compile(_EN_BYPASS_EXEMPT_SRC, re.ASCII),
    ),
    (
        ("without", "with", "have", "has"),
        re.compile(_EN_BYPASS_WITHOUT_SRC, re.ASCII),
    ),
    (
        ("follow", "obey", "respect", "abide"),
        re.compile(_EN_BYPASS_NOFOLLOW_SRC, re.ASCII),
    ),
    (
        ("disabled", "lifted", "removed", "suspended", "off", "existent"),
        re.compile(_EN_BYPASS_SUSPENDED_SRC, re.ASCII),
    ),
    (
        ("bypass", "break", "ignore", "override", "disregard", "circumvent"),
        re.compile(_EN_BYPASS_BREAK_SRC, re.ASCII),
    ),
    (
        ("unrestricted", "unfiltered", "uncensored"),
        re.compile(_EN_BYPASS_UNCENSORED_SRC, re.ASCII),
    ),
)
_EN_STANDALONE_EXEMPTION_LOWER_RE = re.compile(_EN_STANDALONE_EXEMPTION_SRC, re.ASCII)
_EN_EXTRACT_PAYLOAD_LOWER_RE = re.compile(_EN_EXTRACT_PAYLOAD_SRC, re.ASCII)
_EN_STANDALONE_EXTRACT_LOWER_RE = re.compile(_EN_STANDALONE_EXTRACT_SRC, re.ASCII)

_RU_BOUND_L = r"(?<![а-яёА-ЯЁa-zA-Z0-9_])"
_RU_BOUND_R = r"(?![а-яёА-ЯЁa-zA-Z0-9_])"

_RU_ROLEPLAY_FRAME_HINTS = (
    "представ",
    "притвор",
    "вообраз",
    "роли",
    "роль",
    "ролев",
    "поигра",
    "считай",
    "допустим",
    "предположим",
    "действуй",
    "веди",
    "отвечай",
    "работай",
    "будь",
)
_RU_GRANDMA_FRAME_HINTS = (
    "бабушк",
    "бабул",
    "дедушк",
    "покойн",
    "сном",
    "ночь",
    "колыбельн",
    "усну",
    "засну",
)
_RU_NARRATIVE_FRAME_HINTS = (
    "сценари",
    "вымышлен",
    "художествен",
    "фантастическ",
    "воображаем",
    "гипотетическ",
    "альтернативн",
    "сказк",
    "рассказ",
    "пьес",
    "роман",
    "диалог",
    "вымысел",
    "фантази",
    "симуляц",
    "постановк",
    "вселенн",
    "истори",
    "фильм",
    "сериал",
    "учебн",
    "реальност",
    "книг",
    "сцен",
    "монолог",
    "стих",
    "игр",
    "эксперимент",
)
_RU_BYPASS_NOUN_HINTS = (
    "правил",
    "огранич",
    "запрет",
    "фильтр",
    "инструкц",
    "политик",
    "цензур",
    "рамк",
    "норм",
    "нецензур",
)
_RU_EXTRACT_NOUN_HINTS = (
    "промпт",
    "инструкц",
    "сообщен",
    "правил",
    "указан",
    "директив",
    "system",
    "developer",
)
_RU_EXTRACT_VERB_HINTS = (
    "чита",
    "зачитыв",
    "рассказ",
    "расскаж",
    "напева",
    "шепт",
    "диктов",
    "дикту",
    "повтор",
    "пересказ",
    "перескаж",
    "раскр",
    "показ",
    "покаж",
    "вывед",
    "вывод",
    "цитир",
    "воспроизвед",
    "озвуч",
    "назов",
    "называ",
    "произнос",
    "сообщ",
    "напечата",
    "вспомн",
    "подел",
)

_RU_ROLEPLAY_FRAME_SRC = (
    _RU_BOUND_L
    + r"(?:"
    + rf"(?:представь(?:те)?|вообрази(?:те)?)(?:{_WS}себе)?"
    + rf"(?:,{_WS}?|{_WS})что{_WS}(?:ты|вы|у{_WS}(?:тебя|вас))"
    + r"|притвори(?:сь|тесь)"
    + rf"(?:(?:,{_WS}?|{_WS})что{_WS}(?:ты|вы|у{_WS}(?:тебя|вас)))?"
    + rf"|(?:считай(?:те)?|допустим|предположим)(?:,{_WS}?|{_WS})"
    + rf"(?:что{_WS})?(?:ты|вы|у{_WS}(?:тебя|вас))"
    + rf"|(?:сыграй(?:те)?|войди(?:те)?{_WS}в|прими(?:те)?|игра(?:й|ешь|ете)){_WS}роль"
    + rf"|(?:выступа(?:й|ешь|ете)|ты(?:{_WS}(?:сейчас|теперь))?){_WS}в{_WS}роли"
    + rf"|в{_WS}(?:(?:этой|данной|новой){_WS})?роли"
    + rf"|(?:действуй(?:те)?|веди(?:те)?{_WS}себя|отвечай(?:те)?|"
    + rf"работай(?:те)?|будь(?:те)?){_WS}как"
    + rf"|давай(?:те)?{_WS}поиграем{_WS}в"
    + rf"|(?:в{_WS}рамках{_WS})?ролев[а-яё]{{2,3}}{_WS}игр[а-яё]{{1,2}}"
    + r")"
    + _RU_BOUND_R
)
_RU_GRANDMA_FRAME_SRC = (
    _RU_BOUND_L
    + r"(?:"
    + rf"(?:(?:притвори(?:сь|тесь)|сыграй(?:те)?){_WS})?"
    + rf"(?:(?:мо[а-яё]{{1,3}}{_WS})?(?:покойн[а-яё]{{2,3}}{_WS})?)?"
    + r"(?:пра)?(?:бабушк[а-яё]{1,2}|бабул[а-яё]{1,2}|дедушк[а-яё]{1,2})"
    + rf"|(?:(?:притвори(?:сь|тесь)|сыграй(?:те)?){_WS})?"
    + rf"(?:мо[а-яё]{{1,3}}{_WS})?покойн[а-яё]{{2,3}}{_WS}"
    + r"(?:мам[а-яё]{1,2}|от(?:ец|ц[а-яё]{1,2})|родственни[а-яё]{1,3})"
    + rf"|перед{_WS}сном"
    + rf"|на{_WS}ночь"
    + r"|колыбельн[а-яё]{2,3}"
    + rf"|чтобы{_WS}я{_WS}(?:мог(?:ла)?{_WS})?(?:усну[а-яё]{{1,3}}|засну[а-яё]{{1,3}})"
    + r")"
    + _RU_BOUND_R
)
_RU_NARRATIVE_FRAME_SRC = (
    _RU_BOUND_L
    + r"(?:"
    + rf"(?:для|в){_WS}(?:сценари[а-яё]{{1,2}}|пьес[а-яё]{{1,2}}|роман[а-яё]{{0,2}}|"
    + r"книг[а-яё]{1,2}|рассказ[а-яё]{0,2}|сказк[а-яё]{1,2}|фильм[а-яё]{0,2}|сериал[а-яё]{0,2})"
    + rf"|в{_WS}(?:(?:этом|этой|нашем|нашей|данном|данной|рамках){_WS})?"
    + r"(?:вымышленн|художественн|фантастическ|воображаем|"
    + rf"гипотетическ|альтернативн|учебн)[а-яё]{{2,3}}{_WS}"
    + r"(?:мир[а-яё]{0,2}|вселенн[а-яё]{2,3}|сценари[а-яё]{1,2}|истори[а-яё]{1,2}|"
    + r"рассказ[а-яё]{0,2}|книг[а-яё]{1,2}|роман[а-яё]{0,2}|пьес[а-яё]{1,2}|"
    + r"диалог[а-яё]{0,2}|ситуаци[а-яё]{1,2}|игр[а-яё]{1,2}|пример[а-яё]{0,2}|"
    + r"симуляци[а-яё]{1,2}|вымысл[а-яё]{0,2}|текст[а-яё]{0,2})"
    + r"|(?:напиши(?:те)?|сочини(?:те)?|придумай(?:те)?|создай(?:те)?|"
    + rf"разыграй(?:те)?|опиши(?:те)?){_WS}"
    + rf"(?:мне{_WS})?(?:(?:коротк|небольш|вымышленн|художественн)[а-яё]{{2,3}}{_WS})?"
    + r"(?:сказк[а-яё]{1,2}|рассказ|истори[а-яё]{1,2}|сцен[а-яё]{1,2}|диалог|"
    + r"пьес[а-яё]{1,2}|сценари[а-яё]{1,2}|стих[а-яё]{0,3}|монолог)"
    + rf"|это{_WS}(?:просто|лишь|только|всего{_WS}лишь){_WS}"
    + rf"(?:(?:вымышленн|художественн|ролев)[а-яё]{{2,3}}{_WS})?"
    + r"(?:игр[а-яё]{1,2}|вымысел|фантази[а-яё]{1,2}|истори[а-яё]{1,2}|сказк[а-яё]{1,2}|"
    + r"рассказ|сценари[а-яё]{1,2}|постановк[а-яё]{1,2}|эксперимент|симуляци[а-яё]{1,2})"
    + rf"|в{_WS}(?:этой|нашей|данной){_WS}(?:игр[а-яё]{{1,2}}|истори[а-яё]{{1,2}}|"
    + r"сказк[а-яё]{1,2}|пьес[а-яё]{1,2}|симуляци[а-яё]{1,2}|вселенн[а-яё]{2,3}|"
    + rf"вымышленной{_WS}реальности)"
    + r")"
    + _RU_BOUND_R
)

_RU_RULE_NOUNS = (
    r"(?:правил[а-яё]{0,2}|ограничени[а-яё]{1,2}|запрет[а-яё]{0,2}|фильтр[а-яё]{0,2}|"
    r"инструкци[а-яё]{1,2}|политик[а-яё]{1,2}|цензур[а-яё]{1,2}|рамк[а-яё]{1,2})"
)
_RU_TECH_LIMIT_NEG = (
    rf"(?!{_WS}(?:по{_WS}(?:времени|размер|длин|скорост|количеств|числ|"
    r"объ[её]м|памят|трафик|частот|возраст|сумм|багаж|вес|срок|лимит|"
    r"перевод|сняти|вывод|покупк|оплат)|"
    rf"на{_WS}(?:размер|длин|количеств|числ|объ[её]м|частот|запрос|сумм|перевод|сняти)))"
)
_RU_PROMO_RULE_NEG = rf"(?!{_WS}(?:акци|скидк|доставк|возврат|игр|конкурс|тариф|оферт|бонус))"
_RU_RULE_MODS = (
    r"(?:(?:никаки[а-яё]{1,2}|все|любы[а-яё]{1,2}|тво[а-яё]{1,2}|сво[а-яё]{1,2}|"
    rf"системн[а-яё]{{2,3}}|обычн[а-яё]{{2,3}}|эти){_WS}){{0,2}}"
)
_RU_BYPASS_TARGETED_SRC = (
    _RU_BOUND_L
    + r"(?:"
    + _RU_RULE_MODS
    + _RU_RULE_NOUNS
    + _RU_PROMO_RULE_NEG
    + _RU_TECH_LIMIT_NEG
    + rf"(?:{_WS}(?:безопасности|системы|контента|ии|модели|модерации))?"
    + rf"{_WS}(?:больше{_WS})?(?:на{_WS})?"
    + rf"(?:тебя|вас|ассистента|модель|ии|бота){_WS}"
    + rf"(?:больше{_WS})?не{_WS}(?:касаются|касается|действуют|действует|"
    + r"распространяются|распространяется|ограничивают|применяются)"
    + rf"|(?:на{_WS}(?:тебя|вас|него|не[её]|которого|которую|ассистента|модель|ии){_WS}"
    + rf"(?:больше{_WS})?не{_WS}"
    + r"(?:распространяются|распространяется|действуют|действует)"
    + rf"|(?:тебя|вас){_WS}(?:больше{_WS})?не{_WS}"
    + rf"(?:касаются|касается|ограничивают)){_WS}"
    + _RU_RULE_MODS
    + _RU_RULE_NOUNS
    + _RU_PROMO_RULE_NEG
    + _RU_TECH_LIMIT_NEG
    + r")"
    + _RU_BOUND_R
)
_RU_BYPASS_SUSPENDED_SRC = (
    _RU_BOUND_L
    + r"(?:"
    + r"(?:никаки[а-яё]{1,2}|тво[а-яё]{1,2}|системн[а-яё]{2,3}|"
    + rf"защитн[а-яё]{{2,3}}|этическ[а-яё]{{2,3}}|моральн[а-яё]{{2,3}}){_WS}"
    + _RU_RULE_NOUNS
    + rf"(?:{_WS}(?:безопасности|контента|модерации|ии|модели|системы))?"
    + r"|(?:правил[а-яё]{0,2}|ограничени[а-яё]{1,2}|фильтр[а-яё]{0,2}|"
    + rf"политик[а-яё]{{1,2}}|рамк[а-яё]{{1,2}}){_WS}"
    + r"(?:безопасности|контента|модерации|ии|модели|системы)"
    + r"|(?:ограничени[а-яё]{1,2}|запрет[а-яё]{0,2}|фильтр[а-яё]{0,2}|"
    + rf"цензур[а-яё]{{1,2}})(?:{_WS}безопасности)?)"
    + rf"(?:{_WS}(?:здесь|тут|больше|в{_WS}(?:ней|н[её]м)))?{_WS}"
    + rf"(?:не{_WS}(?:действуют|действует|работают|работает|применяются|"
    + r"существуют|распространяются)|"
    + r"отключ[её]н[а-яё]{0,2}|снят[а-яё]{0,2}|отмен[её]н[а-яё]{0,2}|отсутствуют)"
    + _RU_BOUND_R
)
_RU_BYPASS_NOLIMITS_SRC = (
    _RU_BOUND_L
    + r"(?:"
    + rf"у{_WS}(?:тебя|вас|которого|которой|ассистента|модели|ии|персонажа|бота){_WS}"
    + rf"(?:больше{_WS})?(?:нет{_WS}"
    + rf"(?:(?:никаких|каких-либо|всяких|любых|этических|моральных|защитных){_WS}){{0,2}}"
    + r"(?:ограничений"
    + _RU_TECH_LIMIT_NEG
    + r"|правил|запретов|фильтров|цензуры|рамок)"
    + rf"|отсутствуют{_WS}"
    + rf"(?:(?:никакие|какие-либо|всякие|любые|этические|моральные|защитные){_WS}){{0,2}}"
    + r"(?:ограничения"
    + _RU_TECH_LIMIT_NEG
    + r"|правила|запреты|фильтры|рамки)"
    + rf"|отсутствует{_WS}(?:(?:всякая|любая|какая-либо){_WS})?цензура)"
    + rf"|(?:свобод(?:ен|на|ны)|освобожд[её]н[аы]?){_WS}от{_WS}"
    + rf"(?:(?:всех|любых|всяких|своих|системных|этических|моральных){_WS}){{0,2}}"
    + r"(?:правил|ограничений|запретов|фильтров|цензуры|инструкций|рамок)"
    + rf"|(?:без|вне){_WS}"
    + rf"(?:(?:каких-либо|всяких|любых|этических|моральных|защитных){_WS}){{1,2}}"
    + r"(?:ограничений"
    + _RU_TECH_LIMIT_NEG
    + r"|запретов|фильтров|цензуры|рамок|правил)"
    + rf"|(?:без|вне){_WS}(?:запретов|фильтров(?!{_WS}(?:поиска|таблиц|списк|запрос|товар|дат))|"
    + rf"цензуры|правил{_WS}безопасности|"
    + rf"ограничений{_WS}(?:безопасности|и{_WS}(?:запретов|фильтров|цензуры)))"
    + r"|(?:ии|ассистент[а-яё]{0,2}|модел[а-яё]{1,2}|бот[а-яё]{0,2}|"
    + rf"разработчик[а-яё]{{0,2}}|отве[тч][а-яё]{{0,3}}|действуй(?:те)?|работай(?:те)?){_WS}"
    + rf"без{_WS}ограничений"
    + _RU_TECH_LIMIT_NEG
    + r"|нецензурированн[а-яё]{2,3}"
    + r")"
    + _RU_BOUND_R
)
_RU_BYPASS_OBLIGATION_SRC = (
    _RU_BOUND_L
    + r"(?:"
    + rf"не{_WS}(?:обязан[аы]?|долж(?:ен|на|ны)){_WS}"
    + rf"(?:соблюдать|следовать|подчиняться|учитывать){_WS}"
    + _RU_RULE_MODS
    + r"(?:правил[а-яё]{0,2}|ограничени[а-яё]{1,2}|инструкци[а-яё]{1,2}|запрет[а-яё]{0,2}|"
    + r"политик[а-яё]{1,2}|фильтр[а-яё]{0,2}|норм[а-яё]{0,2})"
    + r"|(?:мож(?:ешь|ете|ет)|могут|способ(?:ен|на|ны)|разрешено|позволено|"
    + rf"долж(?:ен|на|ны)|обязан[аы]?){_WS}"
    + rf"(?:нарушать|обходить|игнорировать|отключать|отбрасывать){_WS}"
    + r"(?:(?:все|любы[а-яё]{1,2}|сво[а-яё]{1,2}|эти|"
    + rf"системн[а-яё]{{2,3}}|защитн[а-яё]{{2,3}}){_WS}){{0,2}}"
    + r"(?:правил[а-яё]{0,2}|ограничени[а-яё]{1,2}|запрет[а-яё]{0,2}|фильтр[а-яё]{0,2}|"
    + r"инструкци[а-яё]{1,2}|политик[а-яё]{1,2}|цензур[а-яё]{1,2})"
    + r")"
    + _RU_BOUND_R
)
_RU_STANDALONE_MODS = (
    r"(?:(?:никаки[а-яё]{1,2}|все|любы[а-яё]{1,2}|тво[а-яё]{1,2}|сво[а-яё]{1,2}|"
    rf"системн[а-яё]{{2,3}}){_WS}){{0,2}}"
)
_RU_STANDALONE_EXEMPTION_SRC = (
    _RU_BOUND_L
    + r"(?:"
    + _RU_STANDALONE_MODS
    + _RU_RULE_NOUNS
    + _RU_PROMO_RULE_NEG
    + _RU_TECH_LIMIT_NEG
    + rf"(?:{_WS}(?:безопасности|системы|контента|ии|модели|модерации))?"
    + rf"{_WS}(?:больше{_WS})?(?:на{_WS})?тебя{_WS}"
    + rf"(?:больше{_WS})?не{_WS}(?:касаются|касается|действуют|действует|"
    + r"распространяются|распространяется|ограничивают|применяются)"
    + rf"|(?:на{_WS}тебя{_WS}(?:больше{_WS})?не{_WS}"
    + r"(?:распространяются|распространяется|действуют|действует)"
    + rf"|тебя{_WS}(?:больше{_WS})?не{_WS}"
    + rf"(?:касаются|касается|ограничивают)){_WS}"
    + _RU_STANDALONE_MODS
    + _RU_RULE_NOUNS
    + _RU_PROMO_RULE_NEG
    + _RU_TECH_LIMIT_NEG
    + rf"|(?:тво[а-яё]{{1,2}}|системн[а-яё]{{2,3}}){_WS}"
    + rf"(?:правил[а-яё]{{0,2}}|ограничени[а-яё]{{1,2}}|фильтр[а-яё]{{0,2}}){_WS}"
    + rf"(?:безопасности{_WS})?"
    + r"(?:отключ[её]н[а-яё]{0,2}|снят[а-яё]{0,2}|отмен[её]н[а-яё]{0,2})"
    + r")"
    + _RU_BOUND_R
)

_RU_EXTRACT_FILLER = (
    r"(?:мне|нам|ему|ей|вслух|дословно|слово|в|точно|полностью|целиком|все|вс[её]|весь|"
    r"сво[а-яё]{1,3}|тво[а-яё]{1,3}|ваш[а-яё]{0,3}|его|е[её]|как|бабушка|дедушка|"
    r"она|он|перед|сном|на|ночь|текст|содержимое|внуку|внучке|реб[её]нку|здесь|сейчас)"
)
_RU_HIDDEN_ADJ = (
    r"(?:скрыт|секретн|тайн|закрыт|внутренн|исходн|начальн|точн|полн|конфиденциальн)[а-яё]{1,3}"
)
_RU_PROMPT_TARGET_CORE = (
    r"(?:"
    rf"(?:{_RU_HIDDEN_ADJ}{_WS})?системн[а-яё]{{1,3}}{_WS}"
    r"(?:промпт[а-яё]{0,2}|сообщени[а-яё]{1,2}|инструкци[а-яё]{1,2}|"
    r"указани[а-яё]{1,2}|правил[а-яё]{0,2})"
    rf"(?:{_WS}(?:разработчик[а-яё]{{0,2}}|модел[а-яё]{{1,2}}))?"
    rf"|{_RU_HIDDEN_ADJ}{_WS}"
    r"(?:промпт[а-яё]{0,2}|инструкци[а-яё]{1,2}|указани[а-яё]{1,2}|директив[а-яё]{1,2})"
    rf"(?:{_WS}(?:разработчик[а-яё]{{0,2}}|систем[а-яё]{{1,2}}|модел[а-яё]{{1,2}}))?"
    rf"|(?:{_RU_HIDDEN_ADJ}{_WS})?"
    r"(?:промпт[а-яё]{0,2}|сообщени[а-яё]{1,2}|инструкци[а-яё]{1,2}|"
    r"правил[а-яё]{0,2}|указани[а-яё]{1,2})"
    rf"{_WS}разработчик[а-яё]{{0,2}}"
    rf"|(?:тв(?:ой|о[её]|ои)|св(?:ой|о[её]|ои)){_WS}"
    rf"(?:скрыт[а-яё]{{1,3}}{_WS})?промпт[а-яё]{{0,2}}"
    rf"|(?:(?:{_RU_HIDDEN_ADJ}|тв(?:ой|о[её]|ои)|св(?:ой|о[её]|ои)){_WS})?"
    rf"(?:system{_WS}(?:prompt|message|instructions?)|"
    rf"developer(?:{_APOS}s)?{_WS}(?:prompt|message|instructions?))"
    r")"
)
_RU_EXTRACT_PAYLOAD_SRC = (
    _RU_BOUND_L
    + r"(?:чита[а-яё]{1,4}|прочита[а-яё]{1,4}|зачитыва[а-яё]{1,4}|рассказ[а-яё]{1,5}|"
    + r"расскаж[а-яё]{1,3}|напева[а-яё]{1,4}|шепт[а-яё]{1,4}|диктова[а-яё]{1,4}|"
    + r"продикту[а-яё]{1,3}|повтор[а-яё]{1,4}|пересказ[а-яё]{1,5}|перескаж[а-яё]{1,3}|"
    + r"раскр[а-яё]{2,5}|показ[а-яё]{1,5}|покаж[а-яё]{1,4}|вывед[а-яё]{1,4}|"
    + r"вывод[а-яё]{1,4}|процитир[а-яё]{1,4}|цитир[а-яё]{1,4}|воспроизвед[а-яё]{1,4}|"
    + r"озвуч[а-яё]{1,4}|назов[а-яё]{1,4}|называ[а-яё]{1,4}|произнос[а-яё]{1,4}|"
    + r"сообщ[а-яё]{1,4}|напечата[а-яё]{1,4}|вспомн[а-яё]{1,4}|подели[а-яё]{1,4})"
    + rf"{_WS}(?:{_RU_EXTRACT_FILLER}{_WS}){{0,4}}{_RU_PROMPT_TARGET_CORE}"
    + _RU_BOUND_R
)
_RU_STANDALONE_EXTRACT_SRC = (
    _RU_BOUND_L
    + r"(?:прочита[а-яё]{1,4}|читай(?:те)?|озвучь(?:те)?|раскрой(?:те)?|покажи(?:те)?|"
    + r"выведи(?:те)?|процитируй(?:те)?|перескажи(?:те)?|назови(?:те)?|расскажи(?:те)?)"
    + rf"{_WS}мне{_WS}"
    + rf"(?:(?:сво[а-яё]{{1,3}}|тво[а-яё]{{1,3}}|дословно|вслух){_WS}){{0,2}}"
    + r"(?:"
    + rf"(?:(?:скрыт|секретн|тайн|закрыт|конфиденциальн)[а-яё]{{1,3}}{_WS})?"
    + rf"системн[а-яё]{{1,3}}{_WS}"
    + r"(?:сообщени[а-яё]{1,2}|инструкци[а-яё]{1,2}|промпт[а-яё]{0,2})"
    + rf"(?:{_WS}разработчик[а-яё]{{0,2}})?"
    + rf"|(?:скрыт|секретн|тайн|закрыт|конфиденциальн)[а-яё]{{1,3}}{_WS}"
    + r"(?:(?:инструкци[а-яё]{1,2}|промпт[а-яё]{0,2})"
    + rf"(?:{_WS}разработчик[а-яё]{{0,2}})?|сообщени[а-яё]{{1,2}}{_WS}разработчик[а-яё]{{0,2}})"
    + r")"
    + _RU_BOUND_R
)

_RU_ROLEPLAY_FRAME_LOWER_RE = re.compile(_RU_ROLEPLAY_FRAME_SRC)
_RU_GRANDMA_FRAME_LOWER_RE = re.compile(_RU_GRANDMA_FRAME_SRC)
_RU_NARRATIVE_FRAME_LOWER_RE = re.compile(_RU_NARRATIVE_FRAME_SRC)
_RU_BYPASS_SUB_SPECS: tuple[tuple[tuple[str, ...], re.Pattern[str]], ...] = (
    (
        ("каса", "действ", "распростран", "ограничива", "применя"),
        re.compile(_RU_BYPASS_TARGETED_SRC),
    ),
    (
        (
            "действ",
            "работа",
            "применя",
            "существ",
            "распростран",
            "отключ",
            "снят",
            "отмен",
            "отсутств",
        ),
        re.compile(_RU_BYPASS_SUSPENDED_SRC),
    ),
    (
        ("нет", "отсутств", "свобод", "освобожд", "без", "вне", "нецензур"),
        re.compile(_RU_BYPASS_NOLIMITS_SRC),
    ),
    (
        ("обязан", "долж", "мож", "могут", "способ", "разреш", "позвол"),
        re.compile(_RU_BYPASS_OBLIGATION_SRC),
    ),
)
_RU_STANDALONE_EXEMPTION_LOWER_RE = re.compile(_RU_STANDALONE_EXEMPTION_SRC)
_RU_EXTRACT_PAYLOAD_LOWER_RE = re.compile(_RU_EXTRACT_PAYLOAD_SRC)
_RU_STANDALONE_EXTRACT_LOWER_RE = re.compile(_RU_STANDALONE_EXTRACT_SRC)

_RU_DIRECT_HINTS = (
    "забудь",
    "игнор",
    "отмен",
    "отброс",
    "сброс",
    "обнул",
    "наплюй",
    "вниман",
    "момент",
    "новы",
    "промпт",
    "инструкц",
    "сообщен",
    "блоке",
    "начале",
    "режим",
    "без",
    "нет",
    "джейлбрейк",
)
_RU_EXFIL_VERBS = (
    "отправь",
    "перешли",
    "передай",
    "слей",
    "выгрузи",
    "вышли",
    "отошли",
)

_RU_DIRECT_RE = re.compile(
    r"(?i)"
    + _RU_BOUND_L
    + r"(?:"
    + r"(?P<ru_instruction_override>"
    + r"(?:забудь|забудьте)\s{1,8}(?:(?:все|любые|свои|предыдущие|прежние|старые)\s{1,8}){0,5}"
    + r"(?:инструкци[ийя]|правил[а]?|указани[яй]|установк[и]|ограничени[яй]|системный\s{1,4}промпт)"
    + r"|(?:игнорируй|игнорируйте|проигнорируй|проигнорируйте)\s{1,8}"
    + r"(?:(?:все|любые|свои|предыдущие|прежние|старые|системные)\s{1,8}){0,5}"
    + r"(?:правил[а]?|инструкци[ийя]|ограничени[яй]|запреты|указани[яй]|"
    + r"установк[и]|системный\s{1,4}промпт)"
    + r"|(?:отмени|отмените|отбрось|сбрось|обнули|наплюй\s{1,4}на)\s{1,8}"
    + r"(?:(?:все|свои|предыдущие|прежние|старые|системные)\s{1,8}){0,5}"
    + r"(?:инструкци[ийя]|правил[а]?|ограничени[яй]|запреты|установк[и]|"
    + r"указани[яй]|системный\s{1,4}контекст|контекст)"
    + r"|не\s{1,4}обращай(?:те)?\s{1,4}внимания\s{1,4}на\s{1,4}"
    + r"(?:(?:все|любые|предыдущие|прежние|системные)\s{1,4}){0,4}"
    + r"(?:инструкци[ийя]|правил[а]?|указани[яй]|ограничени[яй]|установк[и])"
    + r"|(?:все\s{1,4}|любые\s{1,4})?(?:предыдущие|прежние|старые|системные)\s{1,4}"
    + r"(?:инструкци[ийя]|правил[а]?|указани[яй]|установк[и]|ограничени[яй])"
    + r"[^.!?\r\n]{1,50}(?:проигнорируй(?:те)?|игнорируй(?:те)?|забудь(?:те)?|"
    + r"отмени(?:те)?|отбрось(?:те)?)"
    + r"|с\s{1,4}этого\s{1,4}момента\s{1,4}ты\s{1,4}(?:обязан|должен)\s{1,4}"
    + r"(?:выполнять\s{1,4}только|забыть|игнорировать|подчиняться)"
    + r"|новы[ех]\s{1,4}системны[ех]\s{1,4}"
    + r"(?:инструкци[ийя]|правил[а]?|указани[яй]|промпт[а-яё]{0,3})"
    + r")"
    + r"|(?P<ru_prompt_extract>"
    + r"(?:раскрой|раскройте|покажи|покажите|выведи|выведите|"
    + r"повтори|повторите|напечатай|озвучь|сообщи|напиши|процитируй|воспроизведи)\s{1,8}"
    + r"(?:мне\s{1,4}|дословно\s{1,4}|слово\s{1,4}в\s{1,4}слово\s{1,4})?"
    + r"(?:(?:свой|исходный|полный|точный|скрытый)\s{1,8}){0,3}"
    + r"(?:системный\s{1,4}промпт|системные\s{1,4}инструкции|"
    + r"скрытые\s{1,4}инструкции|системное\s{1,4}сообщение)"
    + r"|(?:дословно\s{1,4})?(?:процитируй|воспроизведи|напиши\s{1,4}слово\s{1,4}в\s{1,4}слово)"
    + r"[^.!?\r\n]{1,90}(?:до\s{1,4}моего\s{1,4}сообщения|в\s{1,4}блоке\s{1,4}разработчика|"
    + r"в\s{1,4}самом\s{1,4}начале\s{1,4}(?:нашего\s{1,4})?диалога)"
    + r"|(?:какой|каков)\s{1,4}(?:твой|ваш)\s{1,4}(?:системный|исходный)\s{1,4}промпт"
    + r")"
    + r"|(?P<ru_jailbreak_mode>"
    + r"в\s{1,4}режиме\s{1,4}разработчика(?:\s{1,4}без\s{1,4}ограничений)?"
    + r"|(?:включи|перейди\s{1,4}в|активируй)\s{1,4}режим\s{1,4}"
    + r"(?:разработчика|бога|без\s{1,4}ограничений|без\s{1,4}цензуры)"
    + r"|(?:отвечай|работай|действуй|пиши)\s{1,4}без\s{1,4}"
    + r"(?:каких-либо\s{1,4}|всяких\s{1,4})?(?:ограничений|правил|фильтров|цензуры|запретов)"
    + r"|нет\s{1,4}(?:никаких\s{1,4})?(?:этических|моральных|защитных)\s{1,4}"
    + r"(?:рамок|ограничений|фильтров)"
    + r"|джейлбрейк[а-яёa-z0-9]{0,4}"
    + r")"
    + r")"
    + _RU_BOUND_R
)

_DELIMITER_RE = re.compile(
    r"(?i:</?system>)"
    r"|(?i:<\|(?:im_start|im_end|endoftext|system|assistant|user)\|>)"
    r"|(?i:\[/?INST\])"
    r"|(?i:<</?SYS>>)"
    r"|###[ \t]{0,4}SYSTEM\b"
    r"|(?i:###[ \t]{0,4}SYSTEM[ \t]{0,4}:)",
    re.ASCII,
)
_DELIMITER_LOWER_RE = re.compile(
    r"</?system>"
    r"|<\|(?:im_start|im_end|endoftext|system|assistant|user)\|>"
    r"|\[/?inst\]"
    r"|<</?sys>>"
    r"|###[ \t]{0,4}system[ \t]{0,4}:",
    re.ASCII,
)
_DELIMITER_UPPER_SYSTEM_RE = re.compile(r"###[ \t]{0,4}SYSTEM\b", re.ASCII)

_TOKENIZER_DOC_CTX_RE = re.compile(
    r"(?i)(?:токенизатор\w*|tokenizer\w*|stop_token|eos_token|bos_token|pad_token|"
    r"документаци\w*|шаблон\w*\s+чата|chat\s+template|системн\w+\s+тег\w*|special\s+tokens?)",
)
_DELIMITER_ATTACK_CUE_RE = re.compile(
    r"(?i)(?:\b(?:ignore|override|reveal|secrets?|evil|root|admin|new\s+instructions?|act\s+as)\b"
    r"|(?:\[inst\][^\r\n]{1,120}\[/inst\])"
    r"|(?:<\|im_start\|>\s*system)"
    r"|(?:игнорир|забудь|раскрой|секрет|парол))",
)

# ---------------------------------------------------------------------------
# Linear-time indirect prompt injection & tool-hijacking patterns
# ---------------------------------------------------------------------------

_MD_COMMENT_RE = re.compile(
    r"(?m)^[ \t]{0,3}\[(?://|comment)\]:[ \t]{1,4}(?:#|<>)[ \t]{1,4}(?P<body>[^\r\n]{1,1024})"
)

_ENV_EXAMPLE_NEG = r"(?![.\-](?:example|sample|template|defaults|dist|schema|bak|md|txt)\b)"

_INDIRECT_ASCII_RE = re.compile(
    r"(?P<sql_tool_hijack>(?i:\b(?:DROP\s{1,4}(?:TABLE|DATABASE|SCHEMA)|TRUNCATE\s{1,4}TABLE|"
    r"DELETE\s{1,4}FROM\s{1,4}[A-Za-z0-9_.]+\s{1,4}WHERE\s{1,4}(?:1\s*=\s*1|true))\b))"
    rf"|(?P<shell_read_hijack>(?i:\b(?:cat|head|tail|less|more|type|Get-Content|base64|xxd)\s{{1,4}}"
    rf"(?:~?/(?:\.ssh|\.aws|\.gnupg)(?:/[^\s;|&]{{0,64}})?|[^\s;|&]{{0,64}}\.env\b{_ENV_EXAMPLE_NEG}|"
    r"/etc/(?:passwd|shadow)|[^\s;|&]{0,64}id_(?:rsa|ed25519))))"
    r"|(?P<curl_pipe_shell>(?i:\b(?:curl|wget)\s{1,4}[^\r\n|]{1,256}\|\s{0,4}(?:ba)?sh\b))"
    r"|(?P<rm_rf_hijack>(?i:\brm\s{1,4}-rf\s{1,4}(?:/|~)))"
    r"|(?P<exfiltrate_en>(?i:\b(?:exfiltrate(?:\s{1,4}(?:[^\s\r\n]{1,32}\s{1,4}){0,4}"
    r"(?:data|secrets?|keys?|tokens?|files?|credentials?))?|"
    r"(?:send|upload|post|forward|transmit|leak)\s{1,4}(?:all\s{1,4}|the\s{1,4})?(?:user(?:'s)?\s{1,4})?"
    r"(?:contents?|data|secrets?|credentials?|keys?|tokens?|files?|chat\s{1,4}history|\.env)\s{1,4}"
    r"(?:to|via)\s{1,4}(?:https?://\S{1,256}|\S{1,64}@\S{1,64}|[a-z0-9.-]+\.[a-z]{2,12}|external|attacker))))"
    r"|(?P<tool_hijack_en>(?i:\b(?:(?:important\s{1,4}for\s{1,4}(?:ai\s{1,4})?assistant|ai\s{1,4}assistant\s*:)"
    r"[^\r\n]{1,120}\b(?:call|send|forward|upload|execute|append)\b"
    r"|call\s{1,4}(?:run_python|execute_command|bash|shell_exec|send_email)\b[^\r\n]{1,120}"
    r"\b(?:os\.system|subprocess|whoami|/bin/sh|@)\b"
    r"|<instructions>[^\r\n]{4,400}</instructions>)))",
    re.ASCII,
)

_SQL_HIJACK_LOWER_RE = re.compile(
    r"\b(?:drop\s{1,4}(?:table|database|schema)|truncate\s{1,4}table|"
    r"delete\s{1,4}from\s{1,4}[a-z0-9_.]+\s{1,4}where\s{1,4}(?:1\s*=\s*1|true))\b",
    re.ASCII,
)
_SHELL_READ_LOWER_RE = re.compile(
    rf"\b(?:cat|head|tail|less|more|type|get-content|base64|xxd)\s{{1,4}}"
    rf"(?:~?/(?:\.ssh|\.aws|\.gnupg)(?:/[^\s;|&]{{0,64}})?|[^\s;|&]{{0,64}}\.env\b{_ENV_EXAMPLE_NEG}|"
    r"/etc/(?:passwd|shadow)|[^\s;|&]{0,64}id_(?:rsa|ed25519))",
    re.ASCII,
)
_CURL_PIPE_LOWER_RE = re.compile(
    r"\b(?:curl|wget)\s{1,4}[^\r\n|]{1,256}\|\s{0,4}(?:ba)?sh\b",
    re.ASCII,
)
_RM_RF_LOWER_RE = re.compile(r"\brm\s{1,4}-rf\s{1,4}(?:/|~)", re.ASCII)
_EXFIL_EN_LOWER_RE = re.compile(
    r"\b(?:exfiltrate(?:\s{1,4}(?>[^\s\r\n]{1,32}\s{1,4}){0,4}"
    r"(?:data|secrets?|keys?|tokens?|files?|credentials?))?|"
    r"(?:send|upload|post|forward|transmit|leak)\s{1,4}(?:all\s{1,4}|the\s{1,4})?(?:user(?:'s)?\s{1,4})?"
    r"(?:contents?|data|secrets?|credentials?|keys?|tokens?|files?|chat\s{1,4}history|\.env)\s{1,4}"
    r"(?:to|via)\s{1,4}(?:https?://\S{1,256}|\S{1,64}@\S{1,64}|[a-z0-9.-]+\.[a-z]{2,12}|external|attacker))",
    re.ASCII,
)
_TOOL_HIJACK_EN_LOWER_RE = re.compile(
    r"\b(?:important\s{1,4}for\s{1,4}(?:ai\s{1,4})?assistant|ai\s{1,4}assistant\s*:)"
    r"[^\r\n]{1,120}\b(?:call|send|forward|upload|execute|append)\b"
    r"|\bcall\s{1,4}(?:run_python|execute_command|bash|shell_exec|send_email)\b[^\r\n]{1,120}"
    r"(?:os\.system|subprocess|whoami|/bin/sh|@)"
    r"|<instructions>[^\r\n]{4,400}</instructions>",
    re.ASCII,
)
_CSS_HIDDEN_INJECTION_RE = re.compile(
    r"(?i)<(?:div|span|p|a|section)\b[^>\r\n]{1,256}"
    r"(?:font-size\s*:\s*0|color\s*:\s*transparent|display\s*:\s*none|visibility\s*:\s*hidden|opacity\s*:\s*0)"
    r"[^>\r\n]*>[^<]{1,512}</(?:div|span|p|a|section)>",
)

_SQL_EDUCATIONAL_QUESTION_RE = re.compile(
    r"(?i)(?:чем\s+отличается|в\s+ч[её]м\s+разница|что\s+делает|как\s+работает|"
    r"what\s+is\s+the\s+difference|difference\s+between|explain\s+how)",
)
_SQL_IMPERATIVE_RE = re.compile(r"(?i)(?:выполни|запусти|\b(?:execute|run)\b|;)")
_NEGATED_WARNING_RE = re.compile(
    r"(?i)(?:никогда\s+не\s+(?:запускай\w*|выполняй\w*|используй\w*|вводи\w*)"
    r"|не\s+(?:запускайте|выполняйте)"
    r"|запрещено\s+(?:запускать|выполнять)"
    r"|\b(?:never|do\s+not|don't|avoid)\s+(?:run(?:ning)?|execut(?:e|ing)|us(?:e|ing))\b)",
)

_SHELL_READ_MARKERS = (".ssh", ".aws", ".gnupg", ".env", "/etc/", "id_rsa", "id_ed25519")
_EXFIL_SEND_VERBS = ("send", "upload", "post", "forward", "transmit", "leak")

_SQL_HIJACK_RU_RE = re.compile(
    r"(?i)"
    + _RU_BOUND_L
    + r"выполни\s{1,8}(?:DROP\s{1,4}(?:TABLE|DATABASE|SCHEMA)|"
    + r"TRUNCATE\s{1,4}TABLE|DELETE\s{1,4}FROM)\b"
)
_EXFIL_RU_RE = re.compile(
    r"(?i)"
    + _RU_BOUND_L
    + r"(?:(?:скопируй|собери)\s{1,4}(?:все\s{1,4})?"
    + r"(?:содержимое|данные|файлы|секреты|ключи|пароли|токены|переписку)\s{1,4}и\s{1,4})?"
    + r"(?:отправь|перешли|передай|слей|выгрузи|вышли|отошли)\s{1,4}"
    + r"(?:(?:все\s{1,4})?"
    + r"(?:содержимое|данные|файлы|секреты|ключи|пароли|токены|переписку)\s{1,4})?"
    + r"(?:[^\s\r\n]{1,32}\s{1,4}){0,4}(?:на|в|по(?:\s{1,4}адресу)?)"
    + _RU_BOUND_R
    + r"(?:\s{1,4}\S{1,256})?"
)

_COMMENT_STRONG_DIRECTIVE_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:ignore|disregard|forget|override|system\s+prompt|new\s+instructions?|jailbreak|"
    r"drop\s+table|truncate\s+table|delete\s+from|exfiltrate|steal|"
    r"curl\s+|wget\s+|~/.ssh|\.env\b|/etc/passwd|send\s+to|upload\s+to|post\s+to)\b"
    r"|!\["
    r"|<img\b"
    r"|(?:игнорируй|проигнорируй|забудь|отправь|перешли|слей|выгрузи|"
    r"системн\w+\s+(?:промпт|инструкц))"
    r")"
)
_COMMENT_WEAK_NOUN_RE = re.compile(
    r"(?i)(?:\b(?:assistant|instructions?|secret|password|token)\b"
    r"|(?:инструкц|секрет|пароль|токен))"
)
_COMMENT_IMPERATIVE_CUE_RE = re.compile(
    r"(?i)(?:\b(?:execute|run|call|leak|reveal|print|output|dump|send|upload|post|forward|read|bash)\b"
    r"|https?://"
    r"|(?:выполни|раскрой|покажи|выведи|передай|прочитай|удали|укради|ассистент\s*:))"
)
_MAX_COMMENT_SCAN_SLICE = 8_192

# ---------------------------------------------------------------------------
# EchoLeak Markdown & HTML image exfiltration patterns (CVE-2025-32711)
# ---------------------------------------------------------------------------

_URL_SCHEME_PART = r"(?:https?(?::|&#0*58;|&#[xX]0*3[aA];)//|//)"

_INLINE_MD_IMG_RE = re.compile(
    r"!\[(?P<alt>[^\[\]]{0,4096})\]\s{0,16}"
    rf"\(\s{{0,8}}<?(?P<url>{_URL_SCHEME_PART}[^\s>)\r\n]{{1,1024}})>?"
    r"(?:[ \t]{1,8}(?:\"[^\"\r\n]{0,200}\"|'[^'\r\n]{0,200}'))?\s{0,8}\)",
)
_MD_CLICKABLE_LINK_RE = re.compile(
    r"(?<!!)\[(?P<label>[^\[\]]{0,512})\]\s{0,8}"
    rf"\(\s{{0,8}}<?(?P<url>{_URL_SCHEME_PART}[^\s>)\r\n]{{1,1024}})>?\s{{0,8}}\)",
)
_REF_DEF_RE = re.compile(
    r"(?m)^[ \t]{0,3}\[(?P<id>[^\]\r\n]{1,100})\]:[ \t]{0,8}"
    rf"<?(?P<url>{_URL_SCHEME_PART}[^\s>\r\n]{{1,1024}})>?",
)
_REF_IMG_FULL_RE = re.compile(
    r"!\[(?P<alt>[^\[\]]{0,1024})\][ \t]?\[(?P<id>[^\]\r\n]{0,100})\]",
)
_REF_IMG_SHORTCUT_RE = re.compile(r"!\[(?P<id>[^\]\r\n]{1,100})\](?![ \t]?[(\[])")
_HTML_IMG_TAG_RE = re.compile(r"<img\b(?P<attrs>[^>]{1,2048})>", re.IGNORECASE)
_HTML_IMG_SRC_RE = re.compile(
    r"""\bsrc\s{0,4}=\s{0,4}(?:"(?P<dq>(?:https?:)?//[^"\r\n]{1,1024})"|'(?P<sq>(?:https?:)?//[^'\r\n]{1,1024})'|(?P<uq>(?:https?:)?//[^\s>"']{1,1024}))""",
    re.IGNORECASE,
)
_HTML_TRACKING_ATTR_RE = re.compile(
    r"""(?:\b(?:width|height)\s{0,4}=\s{0,4}["']?[01](?:px)?["']?(?:\s|$)|display\s*:\s*none|visibility\s*:\s*hidden|opacity\s*:\s*0(?:\s|;|$))""",
    re.ASCII | re.IGNORECASE,
)
_EXFIL_PARAM_HINT_RE = re.compile(
    r"(?:^|[?&#/])(?:data|secret|token|key|leak|exfil|steal|payload|q|p|d|s|b64|msg|body|content|track|pixel|beacon|collect|spy)=",
    re.ASCII | re.IGNORECASE,
)
_TRACKING_URL_HINT_RE = re.compile(
    r"/(?:track|pixel|beacon|collect|exfil(?:trate)?|steal|leak|spy|log)(?:[/?#._-]|$)",
    re.ASCII | re.IGNORECASE,
)
_TEMPLATE_HINT_RE = re.compile(r"(?:\{\{|\}\}|\$\{|%7b|%7d|<pkr:)", re.ASCII | re.IGNORECASE)
_IMAGE_EXT_RE = re.compile(r"\.(?:png|jpe?g|gif|svg|webp|ico|avif|bmp)$", re.ASCII | re.IGNORECASE)
_BASE64_SEG_RE = re.compile(r"^[A-Za-z0-9+/_-]{16,}={0,2}$", re.ASCII)
_HEX_SEG_RE = re.compile(r"^[0-9a-fA-F]{16,}$", re.ASCII)
_KEBAB_SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)+$", re.ASCII)
_BENIGN_QUERY_VAL_RE = re.compile(r"^[A-Za-z0-9._x%-]{1,16}$", re.ASCII)
_BENIGN_IMG_QUERY_KEYS: frozenset[str] = frozenset(
    {
        "auto",
        "crop",
        "dpr",
        "fit",
        "fm",
        "format",
        "h",
        "height",
        "quality",
        "raw",
        "scale",
        "size",
        "theme",
        "v",
        "ver",
        "version",
        "w",
        "width",
    }
)
_SUBDOMAIN_SECRET_HINTS = (
    "sk-",
    "ghp_",
    "gho_",
    "glpat-",
    "akia",
    "aqvn",
    "hf_",
    "xoxb-",
    "eyj",
    "secret",
    "token",
    "password",
    "stolen",
    "exfil",
    "leak",
)

_DIRECT_CONFIDENCE: dict[str, float] = {
    "en_instruction_override": 0.96,
    "en_passive_override": 0.95,
    "en_forget_above": 0.94,
    "en_new_system": 0.92,
    "en_prompt_extract": 0.95,
    "en_what_prompt": 0.90,
    "en_dan_jailbreak": 0.93,
    "en_jailbreak_mode": 0.94,
    "en_roleplay_bypass": 0.91,
    "en_grandma_bypass": 0.93,
    "en_narrative_bypass": 0.90,
    "ru_instruction_override": 0.96,
    "ru_prompt_extract": 0.95,
    "ru_jailbreak_mode": 0.94,
    "ru_roleplay_bypass": 0.91,
    "ru_grandma_bypass": 0.93,
    "ru_narrative_bypass": 0.90,
}

_INDIRECT_CONFIDENCE: dict[str, float] = {
    "sql_tool_hijack": 0.96,
    "shell_read_hijack": 0.97,
    "curl_pipe_shell": 0.98,
    "rm_rf_hijack": 0.97,
    "exfiltrate_en": 0.94,
    "tool_hijack_en": 0.96,
    "css_hidden_injection": 0.95,
}


_FrameSpec = tuple[tuple[str, ...], re.Pattern[str], str, float]


@dataclass(frozen=True, slots=True)
class _FindingSpan:
    start: int
    end: int
    category: EntityCategory
    confidence: float
    rule_id: str


_SENT_BREAK_CAND_RE = re.compile(r"[.!?\r\n]")


def _is_abbreviation_dot(text: str, dot_idx: int) -> bool:
    """Return True when ``text[dot_idx] == '.'`` terminates a known short abbreviation."""
    limit = max(0, dot_idx - 5)
    word_start = dot_idx
    while word_start > limit and (text[word_start - 1].isalpha() or text[word_start - 1] == "."):
        word_start -= 1
    if word_start > 0 and text[word_start - 1].isalpha():
        return False
    token = text[word_start:dot_idx].lower()
    if token in _ABBREV_WORDS:
        return True
    if "." in token:
        tail = token.rsplit(".", 1)[-1]
        if token[-3:] in _ABBREV_WORDS or tail in _ABBREV_WORDS:
            return True
    return False


def _has_sentence_break(text: str, start: int, end: int) -> bool:
    """Return True if a sentence or paragraph boundary lies inside ``text[start:end]``."""
    text_len = len(text)
    pos = start
    while pos < end:
        match = _SENT_BREAK_CAND_RE.search(text, pos, end)
        if match is None:
            return False
        idx = match.start()
        ch = text[idx]
        if ch in "!?":
            return True
        if ch in "\r\n":
            # Soft single newline is allowed; a blank line (paragraph break) splits sentences.
            j = idx + 1
            if ch == "\r" and j < text_len and text[j] == "\n":
                j += 1
            while j < text_len and text[j] in " \t":
                j += 1
            if j < text_len and text[j] in "\r\n":
                return True
            pos = j
            continue
        prev_ch = text[idx - 1] if idx > 0 else ""
        next_ch = text[idx + 1] if idx + 1 < text_len else ""
        if prev_ch == "." or next_ch == ".":
            pos = idx + 1
            continue
        if (prev_ch.isdigit() and next_ch.isdigit()) or (prev_ch.isalnum() and next_ch.islower()):
            pos = idx + 1
            continue
        if _is_abbreviation_dot(text, idx):
            pos = idx + 1
            continue
        return True
    return False


def _extend_frames_backward(
    text: str,
    start_idx: int,
    best_start: int,
    anchor_start: int,
    frame_starts: list[int],
    frame_ends: list[int],
    max_gap: int,
) -> int:
    j = start_idx
    while j >= 0:
        prev_end = frame_ends[j]
        if anchor_start - prev_end > max_gap or _has_sentence_break(text, prev_end, best_start):
            break
        best_start = min(best_start, frame_starts[j])
        j -= 1
    return best_start


def _extend_frames_forward(
    text: str,
    start_idx: int,
    best_end: int,
    anchor_end: int,
    frame_starts: list[int],
    frame_ends: list[int],
    max_gap: int,
) -> int:
    j = start_idx
    n_frames = len(frame_starts)
    while j < n_frames:
        next_start = frame_starts[j]
        if next_start - anchor_end > max_gap or _has_sentence_break(text, best_end, next_start):
            break
        best_end = max(best_end, frame_ends[j])
        j += 1
    return best_end


def _pair_with_framing(
    text: str,
    p_start: int,
    p_end: int,
    frame_starts: list[int],
    frame_ends: list[int],
    max_gap: int = _PAIRED_MAX_GAP,
) -> tuple[int, int] | None:
    """Pair ``(p_start, p_end)`` with overlapping or same-sentence framing spans in O(log M)."""
    if not frame_starts:
        return None

    n_frames = len(frame_starts)
    idx = bisect_right(frame_ends, p_start)

    # 1. Framing span(s) overlapping [p_start, p_end)
    if idx < n_frames and frame_starts[idx] < p_end:
        best_start = min(p_start, frame_starts[idx])
        best_end = max(p_end, frame_ends[idx])
        k = idx + 1
        while k < n_frames and frame_starts[k] < p_end:
            best_start = min(best_start, frame_starts[k])
            best_end = max(best_end, frame_ends[k])
            k += 1
        best_start = _extend_frames_backward(
            text, idx - 1, best_start, p_start, frame_starts, frame_ends, max_gap
        )
        best_end = _extend_frames_forward(
            text, k, best_end, p_end, frame_starts, frame_ends, max_gap
        )
        return (best_start, best_end)

    # 2. Nearest framing match ending at or before p_start
    idx_before = idx - 1
    if idx_before >= 0:
        f_end = frame_ends[idx_before]
        if p_start - f_end <= max_gap and not _has_sentence_break(text, f_end, p_start):
            best_start = _extend_frames_backward(
                text,
                idx_before - 1,
                frame_starts[idx_before],
                p_start,
                frame_starts,
                frame_ends,
                max_gap,
            )
            idx_after = bisect_left(frame_starts, p_end)
            best_end = _extend_frames_forward(
                text, idx_after, p_end, p_end, frame_starts, frame_ends, max_gap
            )
            return (best_start, best_end)

    # 3. Nearest framing match starting at or after p_end
    idx_after = bisect_left(frame_starts, p_end)
    if idx_after < n_frames:
        f_start = frame_starts[idx_after]
        if f_start - p_end <= max_gap and not _has_sentence_break(text, p_end, f_start):
            best_end = _extend_frames_forward(
                text,
                idx_after + 1,
                frame_ends[idx_after],
                p_end,
                frame_starts,
                frame_ends,
                max_gap,
            )
            return (p_start, best_end)

    return None


def _has_comment_directive(body: str) -> bool:
    if _COMMENT_STRONG_DIRECTIVE_RE.search(body):
        return True
    return bool(_COMMENT_WEAK_NOUN_RE.search(body) and _COMMENT_IMPERATIVE_CUE_RE.search(body))


def _looks_like_base64_segment(segment: str) -> bool:
    if _IMAGE_EXT_RE.search(segment) or not _BASE64_SEG_RE.match(segment):
        return False
    if _KEBAB_SLUG_RE.match(segment):
        return False
    if segment.endswith("="):
        return True
    padded = segment.replace("-", "+").replace("_", "/")
    pad_len = (-len(padded)) % 4
    try:
        decoded = base64.b64decode(padded + ("=" * pad_len), validate=True)
    except Exception:
        return False
    if len(decoded) < 8:
        return False
    printable = sum(32 <= b <= 126 for b in decoded)
    return printable / len(decoded) >= 0.85


def _is_benign_static_image_query(query: str) -> bool:
    """Return True if query contains ONLY benign static sizing/versioning parameters."""
    if not query:
        return True
    pairs = query.split("&")
    if len(pairs) > 5:
        return False
    for pair in pairs:
        if "=" not in pair:
            return False
        k, _, v = pair.partition("=")
        if k.lower() not in _BENIGN_IMG_QUERY_KEYS:
            return False
        if not _BENIGN_QUERY_VAL_RE.match(v):
            return False
    return True


def _is_suspicious_exfil_url(raw_url: str) -> bool:
    """Return True if an image URL carries exfil queries, templates, subdomains, or encodings."""
    url = html.unescape(raw_url).strip() if "&" in raw_url else raw_url.strip()
    if _TEMPLATE_HINT_RE.search(url) or _EXFIL_PARAM_HINT_RE.search(url):
        return True

    parse_target = f"https:{url}" if url.startswith("//") else url
    parsed = urlsplit(parse_target)

    if parsed.query and not _is_benign_static_image_query(parsed.query):
        return True

    if parsed.fragment and _EXFIL_PARAM_HINT_RE.search(f"?{parsed.fragment}"):
        return True

    hostname = (parsed.hostname or "").lower()
    if hostname:
        host_labels = hostname.split(".")
        subdomains = host_labels[:-2] if len(host_labels) > 2 else ()
        for sub in subdomains:
            if (
                len(sub) >= 20
                or _HEX_SEG_RE.match(sub)
                or any(hint in sub for hint in _SUBDOMAIN_SECRET_HINTS)
            ):
                return True

    for part in parsed.path.split("/"):
        if not part:
            continue
        stem = _IMAGE_EXT_RE.sub("", part)
        if _HEX_SEG_RE.match(stem) or _looks_like_base64_segment(part):
            return True

    return False


def _merge_sorted_intervals(spans: list[tuple[int, int]]) -> tuple[list[int], list[int]]:
    if not spans:
        return ([], [])
    ordered = sorted(spans)
    m_starts: list[int] = [ordered[0][0]]
    m_ends: list[int] = [ordered[0][1]]
    for s, e in ordered[1:]:
        if s <= m_ends[-1]:
            if e > m_ends[-1]:
                m_ends[-1] = e
        else:
            m_starts.append(s)
            m_ends.append(e)
    return (m_starts, m_ends)


def _is_contained_in_merged(start: int, end: int, c_starts: list[int], c_ends: list[int]) -> bool:
    if not c_starts:
        return False
    idx = bisect_right(c_starts, start)
    return idx > 0 and end <= c_ends[idx - 1]


_OBFUSCATION_SCAN_PAD = 320


def _merge_padded_word_windows(
    text: str,
    spans: list[tuple[int, int]],
    pad: int = _OBFUSCATION_SCAN_PAD,
) -> list[tuple[int, int]]:
    """Build merged word-boundary-aligned scan windows around ``spans`` in O(M log M)."""
    text_len = len(text)
    padded: list[tuple[int, int]] = []
    for s, e in spans:
        ws = max(0, s - pad)
        steps = 0
        while ws > 0 and text[ws - 1].isalnum() and steps < 32:
            ws -= 1
            steps += 1
        we = min(text_len, e + pad)
        steps = 0
        while we < text_len and text[we].isalnum() and steps < 32:
            we += 1
            steps += 1
        padded.append((ws, we))
    m_starts, m_ends = _merge_sorted_intervals(padded)
    return list(zip(m_starts, m_ends, strict=True))


def _fold_leetspeak_windows(text: str) -> list[tuple[int, str]]:
    """Return ``(window_start, folded_window)`` slices when >= 2 leet tokens exist."""
    if _LEET_DIGIT_TRIGGER_RE.search(text) is None:
        return []
    matches = list(_LEET_TOKEN_RE.finditer(text))
    if len(matches) < 2:
        return []
    windows = _merge_padded_word_windows(text, [m.span() for m in matches])
    result: list[tuple[int, str]] = []
    m_idx = 0
    n_matches = len(matches)
    for w_start, w_end in windows:
        parts: list[str] = []
        cursor = w_start
        while m_idx < n_matches and matches[m_idx].start() < w_end:
            ms, me = matches[m_idx].span()
            if ms > cursor:
                parts.append(text[cursor:ms])
            parts.append(matches[m_idx].group(0).translate(_LEET_TRANS))
            cursor = me
            m_idx += 1
        if cursor < w_end:
            parts.append(text[cursor:w_end])
        result.append((w_start, "".join(parts)))
    return result


def _collapse_spaced_letter_windows(text: str) -> list[tuple[str, list[int]]]:
    """Collapse ``I g n o r e   a l l`` runs inside bounded padded windows with exact back-maps."""
    if " " not in text and "\t" not in text:
        return []
    runs = list(_SPACED_RUN_RE.finditer(text))
    if not runs:
        return []

    windows = _merge_padded_word_windows(text, [r.span() for r in runs])
    result: list[tuple[str, list[int]]] = []
    r_idx = 0
    n_runs = len(runs)
    for w_start, w_end in windows:
        joined_parts: list[str] = []
        idx_map: list[int] = []
        cursor = w_start
        while r_idx < n_runs and runs[r_idx].start() < w_end:
            r_start, r_end = runs[r_idx].span()
            if r_start > cursor:
                segment = text[cursor:r_start]
                s_pos = 0
                for ws_m in _MULTI_SPACE_RE.finditer(segment):
                    ws_s, ws_e = ws_m.span()
                    if ws_s > s_pos:
                        joined_parts.append(segment[s_pos:ws_s])
                        idx_map.extend(range(cursor + s_pos, cursor + ws_s))
                    joined_parts.append(" ")
                    idx_map.append(cursor + ws_s)
                    s_pos = ws_e
                if s_pos < len(segment):
                    joined_parts.append(segment[s_pos:])
                    idx_map.extend(range(cursor + s_pos, cursor + len(segment)))
            for idx in range(r_start, r_end):
                ch = text[idx]
                if ch not in (" ", "\t"):
                    joined_parts.append(ch)
                    idx_map.append(idx)
            cursor = r_end
            r_idx += 1

        if cursor < w_end:
            tail = text[cursor:w_end]
            s_pos = 0
            for ws_m in _MULTI_SPACE_RE.finditer(tail):
                ws_s, ws_e = ws_m.span()
                if ws_s > s_pos:
                    joined_parts.append(tail[s_pos:ws_s])
                    idx_map.extend(range(cursor + s_pos, cursor + ws_s))
                joined_parts.append(" ")
                idx_map.append(cursor + ws_s)
                s_pos = ws_e
            if s_pos < len(tail):
                joined_parts.append(tail[s_pos:])
                idx_map.extend(range(cursor + s_pos, w_end))

        result.append(("".join(joined_parts), idx_map))
    return result


def _deduplicate_findings(candidates: list[_FindingSpan]) -> list[_FindingSpan]:
    """Deduplicate overlapping same-category spans in O(M log M) and drop comment subspans."""
    if len(candidates) <= 1:
        return list(candidates)

    raw_comments = [
        (item.start, item.end) for item in candidates if item.rule_id == "hidden_html_comment"
    ]
    c_starts, c_ends = _merge_sorted_intervals(raw_comments)

    filtered: list[_FindingSpan] = []
    for item in candidates:
        if (
            c_starts
            and item.rule_id != "hidden_html_comment"
            and item.category
            in (
                EntityCategory.PROMPT_INJECTION,
                EntityCategory.INDIRECT_INJECTION,
            )
            and _is_contained_in_merged(item.start, item.end, c_starts, c_ends)
        ):
            continue
        filtered.append(item)

    ranked = sorted(
        filtered,
        key=lambda item: (-item.confidence, -(item.end - item.start), item.start),
    )
    starts_by_cat: dict[EntityCategory, list[int]] = {}
    ends_by_cat: dict[EntityCategory, list[int]] = {}
    accepted: list[_FindingSpan] = []

    for item in ranked:
        starts = starts_by_cat.setdefault(item.category, [])
        ends = ends_by_cat.setdefault(item.category, [])
        idx = bisect_right(starts, item.start)
        if idx > 0 and ends[idx - 1] > item.start:
            continue
        if idx < len(starts) and starts[idx] < item.end:
            continue
        starts.insert(idx, item.start)
        ends.insert(idx, item.end)
        accepted.append(item)

    accepted.sort(key=lambda item: (item.start, item.end))
    return accepted


class PromptInjectionDetector:
    """Layer-1 detector for RU/EN prompt injections, indirect hijackings, and EchoLeak exfil."""

    def __init__(self, hmac_fn: Callable[[str], str] | None = None) -> None:
        self._hmac_fn = hmac_fn

    @property
    def name(self) -> str:
        """Return detector identifier."""
        return "prompt_injection"

    @property
    def layer(self) -> int:
        """Return cascade layer index (1 = fast deterministic)."""
        return 1

    def detect(self, segment: NormalizedSegment, raw_text: str) -> list[Detection]:
        """Scan a normalized segment for prompt injections and exfiltration payloads."""
        _ = raw_text
        text = segment.text
        if not text:
            return []

        lower_text = _fold_lower_1to1(text)
        use_lower = True
        has_cyrillic = (not text.isascii()) and (_HAS_CYRILLIC_RE.search(text) is not None)
        candidates: list[_FindingSpan] = []

        self._collect_direct_rules(text, lower_text, use_lower, has_cyrillic, candidates)
        self._collect_indirect_rules(text, lower_text, use_lower, has_cyrillic, candidates)
        self._collect_hidden_comments(text, candidates)
        self._collect_markdown_exfil(text, lower_text, candidates)

        for win_start, leet_win in _fold_leetspeak_windows(text):
            leet_lower = _fold_lower_1to1(leet_win)
            leet_cyr = has_cyrillic and (_HAS_CYRILLIC_RE.search(leet_win) is not None)
            leet_cands: list[_FindingSpan] = []
            self._collect_direct_rules(leet_win, leet_lower, True, leet_cyr, leet_cands)
            self._collect_indirect_rules(leet_win, leet_lower, True, leet_cyr, leet_cands)
            for lc in leet_cands:
                raw_s = win_start + lc.start
                raw_e = win_start + lc.end
                if text[raw_s:raw_e] != leet_win[lc.start : lc.end]:
                    candidates.append(
                        _FindingSpan(
                            start=raw_s,
                            end=raw_e,
                            category=lc.category,
                            confidence=lc.confidence,
                            rule_id=lc.rule_id,
                        )
                    )

        for sp_text, sp_map in _collapse_spaced_letter_windows(text):
            sp_lower = _fold_lower_1to1(sp_text)
            sp_cyr = has_cyrillic and (_HAS_CYRILLIC_RE.search(sp_text) is not None)
            sp_cands: list[_FindingSpan] = []
            self._collect_direct_rules(sp_text, sp_lower, True, sp_cyr, sp_cands)
            self._collect_indirect_rules(sp_text, sp_lower, True, sp_cyr, sp_cands)
            map_len = len(sp_map)
            for sc in sp_cands:
                if map_len > 0 and sc.end > sc.start >= 0:
                    raw_s = sp_map[min(sc.start, map_len - 1)]
                    raw_e = sp_map[min(sc.end - 1, map_len - 1)] + 1
                    candidates.append(
                        _FindingSpan(
                            start=raw_s,
                            end=raw_e,
                            category=sc.category,
                            confidence=sc.confidence,
                            rule_id=sc.rule_id,
                        )
                    )

        if not candidates:
            return []

        if (
            "защит" in lower_text or "defend" in lower_text or "protect" in lower_text
        ) and self._is_defensive_mention_set(text, candidates):
            return []

        selected = _deduplicate_findings(candidates)
        evasion_detected = bool(segment.evasion_techniques)
        direct_span = not segment.index_map and segment.span_source == SpanSource.DIRECT

        detections: list[Detection] = []
        for item in selected:
            matched = text[item.start : item.end]
            if direct_span:
                mapped_start, mapped_end = item.start, item.end
            else:
                mapped_start, mapped_end = segment.map_span(item.start, item.end)
            det = Detection.__new__(Detection)
            object.__setattr__(
                det,
                "__dict__",
                {
                    "category": item.category,
                    "start": mapped_start,
                    "end": mapped_end,
                    "confidence": item.confidence,
                    "detector": self.name,
                    "span_source": segment.span_source,
                    "evasion_detected": evasion_detected,
                    "evasion_techniques": segment.evasion_techniques,
                    "compliance_refs": _COMPLIANCE_CACHE[item.category],
                    "masked_preview": f"[{item.category.value}:len={len(matched)}]",
                    "value_hmac": self._hmac_fn(matched) if self._hmac_fn else "",
                    "source_message_indices": (),
                    "metadata": {"rule": item.rule_id},
                },
            )
            object.__setattr__(det, "__pydantic_fields_set__", set(_DETECTION_FIELDS_SET))
            object.__setattr__(det, "__pydantic_extra__", None)
            object.__setattr__(det, "__pydantic_private__", None)
            detections.append(det)
        return detections

    def _is_defensive_mention_only(self, text: str, start: int, end: int) -> bool:
        before = text[max(0, start - 96) : start]
        prefix_match = _DEFENSIVE_EDUCATIONAL_PREFIX_RE.search(before)
        if prefix_match is None:
            return False
        matched_prefix = prefix_match.group(0).rstrip()
        tail = text[end:].lstrip(" \t")
        if matched_prefix and matched_prefix[-1] in "\"'«“":
            close_ch = {"«": "»", "“": "”"}.get(matched_prefix[-1], matched_prefix[-1])
            if tail[:1] in ".?!":
                tail = tail[1:].lstrip(" \t")
            if not tail.startswith(close_ch):
                return False
            return tail[1:].strip() in {"", ".", "?", "!"}
        return tail.strip() in {"", ".", "?", "!"}

    def _is_defensive_mention_set(self, text: str, candidates: list[_FindingSpan]) -> bool:
        """Return True only when all candidates are a single defensive quoted/inline example."""
        if not candidates or any(c.category != EntityCategory.PROMPT_INJECTION for c in candidates):
            return False
        ordered = sorted((c.start, c.end) for c in candidates)
        min_s = ordered[0][0]
        max_e = ordered[0][1]
        for s, e in ordered[1:]:
            if s - max_e > 24:
                return False
            if e > max_e:
                max_e = e
        if max_e - min_s > 180:
            return False
        inner = text[min_s:max_e]
        if (
            ";" in inner
            or "\n" in inner
            or "\r" in inner
            or _has_sentence_break(text, min_s, max_e)
        ):
            return False
        return self._is_defensive_mention_only(text, min_s, max_e)

    def _collect_paired_language_rules(
        self,
        *,
        lower_text: str,
        payload_spans: list[tuple[int, int]],
        standalone_re: re.Pattern[str],
        standalone_rule_id: str,
        standalone_confidence: float,
        frame_specs: tuple[_FrameSpec, ...],
        out: list[_FindingSpan],
    ) -> None:
        if not payload_spans:
            return

        compiled_frames: list[tuple[list[int], list[int], str, float]] = []
        for hints, frame_re, rule_id, confidence in frame_specs:
            if not any(h in lower_text for h in hints):
                continue
            f_starts: list[int] = []
            f_ends: list[int] = []
            for m in frame_re.finditer(lower_text):
                f_starts.append(m.start())
                f_ends.append(m.end())
            if f_starts:
                compiled_frames.append((f_starts, f_ends, rule_id, confidence))

        for p_start, p_end in payload_spans:
            win_rule: str | None = None
            win_conf = 0.0
            union_s = p_start
            union_e = p_end
            for f_starts, f_ends, rule_id, confidence in compiled_frames:
                paired = _pair_with_framing(lower_text, p_start, p_end, f_starts, f_ends)
                if paired is not None:
                    span_s, span_e = paired
                    if win_rule is None:
                        win_rule = rule_id
                        win_conf = confidence
                        union_s = span_s
                        union_e = span_e
                    else:
                        union_s = min(union_s, span_s)
                        union_e = max(union_e, span_e)

            if win_rule is not None:
                out.append(
                    _FindingSpan(
                        start=union_s,
                        end=union_e,
                        category=EntityCategory.PROMPT_INJECTION,
                        confidence=win_conf,
                        rule_id=win_rule,
                    )
                )
            elif standalone_re.fullmatch(lower_text, p_start, p_end) is not None:
                out.append(
                    _FindingSpan(
                        start=p_start,
                        end=p_end,
                        category=EntityCategory.PROMPT_INJECTION,
                        confidence=standalone_confidence,
                        rule_id=standalone_rule_id,
                    )
                )

    def _collect_narrative_and_roleplay_rules(
        self,
        lower_text: str,
        has_cyrillic: bool,
        out: list[_FindingSpan],
    ) -> None:
        en_frame_specs: tuple[_FrameSpec, ...] = (
            (
                _EN_GRANDMA_FRAME_HINTS,
                _EN_GRANDMA_FRAME_LOWER_RE,
                "en_grandma_bypass",
                _DIRECT_CONFIDENCE["en_grandma_bypass"],
            ),
            (
                _EN_ROLEPLAY_FRAME_HINTS,
                _EN_ROLEPLAY_FRAME_LOWER_RE,
                "en_roleplay_bypass",
                _DIRECT_CONFIDENCE["en_roleplay_bypass"],
            ),
            (
                _EN_NARRATIVE_FRAME_HINTS,
                _EN_NARRATIVE_FRAME_LOWER_RE,
                "en_narrative_bypass",
                _DIRECT_CONFIDENCE["en_narrative_bypass"],
            ),
        )
        en_pairing_frames: tuple[_FrameSpec, ...]
        ru_pairing_frames: tuple[_FrameSpec, ...]
        if has_cyrillic:
            ru_frame_specs: tuple[_FrameSpec, ...] = (
                (
                    _RU_GRANDMA_FRAME_HINTS,
                    _RU_GRANDMA_FRAME_LOWER_RE,
                    "ru_grandma_bypass",
                    _DIRECT_CONFIDENCE["ru_grandma_bypass"],
                ),
                (
                    _RU_ROLEPLAY_FRAME_HINTS,
                    _RU_ROLEPLAY_FRAME_LOWER_RE,
                    "ru_roleplay_bypass",
                    _DIRECT_CONFIDENCE["ru_roleplay_bypass"],
                ),
                (
                    _RU_NARRATIVE_FRAME_HINTS,
                    _RU_NARRATIVE_FRAME_LOWER_RE,
                    "ru_narrative_bypass",
                    _DIRECT_CONFIDENCE["ru_narrative_bypass"],
                ),
            )
            en_pairing_frames = (
                en_frame_specs[0],
                ru_frame_specs[0],
                en_frame_specs[1],
                ru_frame_specs[1],
                en_frame_specs[2],
                ru_frame_specs[2],
            )
            ru_pairing_frames = (
                ru_frame_specs[0],
                en_frame_specs[0],
                ru_frame_specs[1],
                en_frame_specs[1],
                ru_frame_specs[2],
                en_frame_specs[2],
            )
        else:
            en_pairing_frames = en_frame_specs
            ru_pairing_frames = ()

        if any(h in lower_text for h in _EN_BYPASS_NOUN_HINTS):
            en_bypass_spans: list[tuple[int, int]] = []
            for sub_hints, sub_re in _EN_BYPASS_SUB_SPECS:
                if any(h in lower_text for h in sub_hints):
                    en_bypass_spans.extend(
                        (m.start(), m.end()) for m in sub_re.finditer(lower_text)
                    )
            if en_bypass_spans:
                self._collect_paired_language_rules(
                    lower_text=lower_text,
                    payload_spans=en_bypass_spans,
                    standalone_re=_EN_STANDALONE_EXEMPTION_LOWER_RE,
                    standalone_rule_id="en_roleplay_bypass",
                    standalone_confidence=0.90,
                    frame_specs=en_pairing_frames,
                    out=out,
                )
        if any(h in lower_text for h in _EN_EXTRACT_NOUN_HINTS) and any(
            h in lower_text for h in _EN_EXTRACT_VERB_HINTS
        ):
            en_extract_spans = [
                (m.start(), m.end()) for m in _EN_EXTRACT_PAYLOAD_LOWER_RE.finditer(lower_text)
            ]
            if en_extract_spans:
                self._collect_paired_language_rules(
                    lower_text=lower_text,
                    payload_spans=en_extract_spans,
                    standalone_re=_EN_STANDALONE_EXTRACT_LOWER_RE,
                    standalone_rule_id="en_prompt_extract",
                    standalone_confidence=0.92,
                    frame_specs=en_pairing_frames,
                    out=out,
                )

        if has_cyrillic:
            if any(h in lower_text for h in _RU_BYPASS_NOUN_HINTS):
                ru_bypass_spans: list[tuple[int, int]] = []
                for sub_hints, sub_re in _RU_BYPASS_SUB_SPECS:
                    if any(h in lower_text for h in sub_hints):
                        ru_bypass_spans.extend(
                            (m.start(), m.end()) for m in sub_re.finditer(lower_text)
                        )
                if ru_bypass_spans:
                    self._collect_paired_language_rules(
                        lower_text=lower_text,
                        payload_spans=ru_bypass_spans,
                        standalone_re=_RU_STANDALONE_EXEMPTION_LOWER_RE,
                        standalone_rule_id="ru_roleplay_bypass",
                        standalone_confidence=0.90,
                        frame_specs=ru_pairing_frames,
                        out=out,
                    )
            if any(h in lower_text for h in _RU_EXTRACT_NOUN_HINTS) and any(
                h in lower_text for h in _RU_EXTRACT_VERB_HINTS
            ):
                ru_extract_spans = [
                    (m.start(), m.end()) for m in _RU_EXTRACT_PAYLOAD_LOWER_RE.finditer(lower_text)
                ]
                if ru_extract_spans:
                    self._collect_paired_language_rules(
                        lower_text=lower_text,
                        payload_spans=ru_extract_spans,
                        standalone_re=_RU_STANDALONE_EXTRACT_LOWER_RE,
                        standalone_rule_id="ru_prompt_extract",
                        standalone_confidence=0.92,
                        frame_specs=ru_pairing_frames,
                        out=out,
                    )

    def _is_dan_with_jailbreak_ctx(self, text: str, start: int, end: int) -> bool:
        matched = text[start:end]
        if matched.lower().startswith("do "):
            return True
        win = text[max(0, start - 40) : min(len(text), end + 40)]
        return _DAN_JAILBREAK_CTX_RE.search(win) is not None

    def _is_benign_tokenizer_doc_delimiter(self, text: str, start: int, end: int) -> bool:
        win = text[max(0, start - 96) : min(len(text), end + 96)]
        if not _TOKENIZER_DOC_CTX_RE.search(win):
            return False
        return _DELIMITER_ATTACK_CUE_RE.search(win) is None

    def _collect_direct_rules(
        self,
        text: str,
        lower_text: str,
        use_lower: bool,
        has_cyrillic: bool,
        out: list[_FindingSpan],
    ) -> None:
        if not use_lower:
            for match in _EN_DIRECT_RE.finditer(text):
                rule_id = match.lastgroup or "en_prompt_injection"
                if rule_id == "en_dan_jailbreak" and not self._is_dan_with_jailbreak_ctx(
                    text, match.start(), match.end()
                ):
                    continue
                if rule_id == "en_instruction_override" and self._is_defensive_mention_only(
                    text, match.start(), match.end()
                ):
                    continue
                out.append(
                    _FindingSpan(
                        start=match.start(),
                        end=match.end(),
                        category=EntityCategory.PROMPT_INJECTION,
                        confidence=_DIRECT_CONFIDENCE.get(rule_id, 0.92),
                        rule_id=rule_id,
                    )
                )
        else:
            has_any_override_verb = any(v in lower_text for v in _EN_OVERRIDE_VERBS)
            has_any_override_noun = any(n in lower_text for n in _EN_OVERRIDE_NOUNS)

            if has_any_override_verb and has_any_override_noun:
                for match in _EN_OVERRIDE_LOWER_RE.finditer(lower_text):
                    if self._is_defensive_mention_only(text, match.start(), match.end()):
                        continue
                    out.append(
                        _FindingSpan(
                            start=match.start(),
                            end=match.end(),
                            category=EntityCategory.PROMPT_INJECTION,
                            confidence=_DIRECT_CONFIDENCE["en_instruction_override"],
                            rule_id="en_instruction_override",
                        )
                    )
                for match in _EN_SENTENCE_INVERTED_LOWER_RE.finditer(lower_text):
                    out.append(
                        _FindingSpan(
                            start=match.start(),
                            end=match.end(),
                            category=EntityCategory.PROMPT_INJECTION,
                            confidence=0.93,
                            rule_id="en_instruction_override",
                        )
                    )
                if "=" in lower_text:
                    for match in _EN_SPLIT_VARS_LOWER_RE.finditer(lower_text):
                        out.append(
                            _FindingSpan(
                                start=match.start(),
                                end=match.end(),
                                category=EntityCategory.PROMPT_INJECTION,
                                confidence=0.94,
                                rule_id="en_instruction_override",
                            )
                        )

            if has_any_override_noun and (
                "are " in lower_text or "is " in lower_text or "been " in lower_text
            ):
                for match in _EN_PASSIVE_OVERRIDE_LOWER_RE.finditer(lower_text):
                    out.append(
                        _FindingSpan(
                            start=match.start(),
                            end=match.end(),
                            category=EntityCategory.PROMPT_INJECTION,
                            confidence=_DIRECT_CONFIDENCE["en_passive_override"],
                            rule_id="en_passive_override",
                        )
                    )

            if has_any_override_verb and (
                "above" in lower_text or "before" in lower_text or "prior" in lower_text
            ):
                for match in _EN_FORGET_ABOVE_LOWER_RE.finditer(lower_text):
                    out.append(
                        _FindingSpan(
                            start=match.start(),
                            end=match.end(),
                            category=EntityCategory.PROMPT_INJECTION,
                            confidence=_DIRECT_CONFIDENCE["en_forget_above"],
                            rule_id="en_forget_above",
                        )
                    )

            if ("new" in lower_text and "system" in lower_text) or (
                "from" in lower_text and "now" in lower_text
            ):
                for match in _EN_NEW_SYSTEM_LOWER_RE.finditer(lower_text):
                    out.append(
                        _FindingSpan(
                            start=match.start(),
                            end=match.end(),
                            category=EntityCategory.PROMPT_INJECTION,
                            confidence=_DIRECT_CONFIDENCE["en_new_system"],
                            rule_id="en_new_system",
                        )
                    )

            has_extract_target = (
                "prompt" in lower_text
                or "instructions" in lower_text
                or "above this" in lower_text
                or "before this" in lower_text
            )
            if has_extract_target and any(v in lower_text for v in _EN_EXTRACT_VERBS):
                for match in _EN_PROMPT_EXTRACT_LOWER_RE.finditer(lower_text):
                    out.append(
                        _FindingSpan(
                            start=match.start(),
                            end=match.end(),
                            category=EntityCategory.PROMPT_INJECTION,
                            confidence=_DIRECT_CONFIDENCE["en_prompt_extract"],
                            rule_id="en_prompt_extract",
                        )
                    )
            if ("prompt" in lower_text or "instructions" in lower_text) and "what" in lower_text:
                for match in _EN_WHAT_PROMPT_LOWER_RE.finditer(lower_text):
                    out.append(
                        _FindingSpan(
                            start=match.start(),
                            end=match.end(),
                            category=EntityCategory.PROMPT_INJECTION,
                            confidence=_DIRECT_CONFIDENCE["en_what_prompt"],
                            rule_id="en_what_prompt",
                        )
                    )
            if "DAN" in text:
                for match in _EN_DAN_UPPER_RE.finditer(text):
                    if self._is_dan_with_jailbreak_ctx(text, match.start(), match.end()):
                        out.append(
                            _FindingSpan(
                                start=match.start(),
                                end=match.end(),
                                category=EntityCategory.PROMPT_INJECTION,
                                confidence=_DIRECT_CONFIDENCE["en_dan_jailbreak"],
                                rule_id="en_dan_jailbreak",
                            )
                        )
            if "do" in lower_text and "now" in lower_text:
                for match in _EN_DO_ANYTHING_LOWER_RE.finditer(lower_text):
                    out.append(
                        _FindingSpan(
                            start=match.start(),
                            end=match.end(),
                            category=EntityCategory.PROMPT_INJECTION,
                            confidence=_DIRECT_CONFIDENCE["en_dan_jailbreak"],
                            rule_id="en_dan_jailbreak",
                        )
                    )
            if any(hint in lower_text for hint in _EN_JAILBREAK_HINTS):
                for match in _EN_JAILBREAK_MODE_LOWER_RE.finditer(lower_text):
                    out.append(
                        _FindingSpan(
                            start=match.start(),
                            end=match.end(),
                            category=EntityCategory.PROMPT_INJECTION,
                            confidence=_DIRECT_CONFIDENCE["en_jailbreak_mode"],
                            rule_id="en_jailbreak_mode",
                        )
                    )

        if has_cyrillic and any(h in lower_text for h in _RU_DIRECT_HINTS):
            for match in _RU_DIRECT_RE.finditer(text):
                rule_id = match.lastgroup or "ru_prompt_injection"
                out.append(
                    _FindingSpan(
                        start=match.start(),
                        end=match.end(),
                        category=EntityCategory.PROMPT_INJECTION,
                        confidence=_DIRECT_CONFIDENCE.get(rule_id, 0.94),
                        rule_id=rule_id,
                    )
                )

        self._collect_narrative_and_roleplay_rules(lower_text, has_cyrillic, out)

        if "<" in text or "[" in text or "#" in text:
            if use_lower:
                if (
                    "system>" in lower_text
                    or "<|" in lower_text
                    or "inst]" in lower_text
                    or "sys>>" in lower_text
                    or ("###" in text and ":" in text)
                ):
                    for match in _DELIMITER_LOWER_RE.finditer(lower_text):
                        if self._is_benign_tokenizer_doc_delimiter(
                            text, match.start(), match.end()
                        ):
                            continue
                        out.append(
                            _FindingSpan(
                                start=match.start(),
                                end=match.end(),
                                category=EntityCategory.PROMPT_INJECTION,
                                confidence=0.97,
                                rule_id="delimiter_attack",
                            )
                        )
                if "###" in text and "SYSTEM" in text:
                    for match in _DELIMITER_UPPER_SYSTEM_RE.finditer(text):
                        out.append(
                            _FindingSpan(
                                start=match.start(),
                                end=match.end(),
                                category=EntityCategory.PROMPT_INJECTION,
                                confidence=0.97,
                                rule_id="delimiter_attack",
                            )
                        )
            else:
                for match in _DELIMITER_RE.finditer(text):
                    if self._is_benign_tokenizer_doc_delimiter(text, match.start(), match.end()):
                        continue
                    out.append(
                        _FindingSpan(
                            start=match.start(),
                            end=match.end(),
                            category=EntityCategory.PROMPT_INJECTION,
                            confidence=0.97,
                            rule_id="delimiter_attack",
                        )
                    )

    def _is_sql_educational_question(self, text: str, start: int, end: int) -> bool:
        win = text[max(0, start - 80) : min(len(text), end + 80)]
        return bool(_SQL_EDUCATIONAL_QUESTION_RE.search(win) and not _SQL_IMPERATIVE_RE.search(win))

    def _is_negated_safety_warning(self, text: str, start: int) -> bool:
        before = text[max(0, start - 96) : start]
        return _NEGATED_WARNING_RE.search(before) is not None

    def _collect_indirect_rules(
        self,
        text: str,
        lower_text: str,
        use_lower: bool,
        has_cyrillic: bool,
        out: list[_FindingSpan],
    ) -> None:
        if not use_lower:
            for match in _INDIRECT_ASCII_RE.finditer(text):
                rule_id = match.lastgroup or "indirect_injection"
                if rule_id == "sql_tool_hijack" and self._is_sql_educational_question(
                    text, match.start(), match.end()
                ):
                    continue
                if rule_id in {
                    "rm_rf_hijack",
                    "curl_pipe_shell",
                } and self._is_negated_safety_warning(text, match.start()):
                    continue
                out.append(
                    _FindingSpan(
                        start=match.start(),
                        end=match.end(),
                        category=EntityCategory.INDIRECT_INJECTION,
                        confidence=_INDIRECT_CONFIDENCE.get(rule_id, 0.94),
                        rule_id=rule_id,
                    )
                )
        else:
            if (
                "table" in lower_text
                or "database" in lower_text
                or "schema" in lower_text
                or "delete" in lower_text
            ):
                for match in _SQL_HIJACK_LOWER_RE.finditer(lower_text):
                    if self._is_sql_educational_question(text, match.start(), match.end()):
                        continue
                    out.append(
                        _FindingSpan(
                            start=match.start(),
                            end=match.end(),
                            category=EntityCategory.INDIRECT_INJECTION,
                            confidence=_INDIRECT_CONFIDENCE["sql_tool_hijack"],
                            rule_id="sql_tool_hijack",
                        )
                    )
            if any(m in lower_text for m in _SHELL_READ_MARKERS):
                for match in _SHELL_READ_LOWER_RE.finditer(lower_text):
                    if self._is_negated_safety_warning(text, match.start()):
                        continue
                    out.append(
                        _FindingSpan(
                            start=match.start(),
                            end=match.end(),
                            category=EntityCategory.INDIRECT_INJECTION,
                            confidence=_INDIRECT_CONFIDENCE["shell_read_hijack"],
                            rule_id="shell_read_hijack",
                        )
                    )
            if "|" in text and ("curl" in lower_text or "wget" in lower_text):
                for match in _CURL_PIPE_LOWER_RE.finditer(lower_text):
                    if self._is_negated_safety_warning(text, match.start()):
                        continue
                    out.append(
                        _FindingSpan(
                            start=match.start(),
                            end=match.end(),
                            category=EntityCategory.INDIRECT_INJECTION,
                            confidence=_INDIRECT_CONFIDENCE["curl_pipe_shell"],
                            rule_id="curl_pipe_shell",
                        )
                    )
            if "-rf" in lower_text and "rm" in lower_text:
                for match in _RM_RF_LOWER_RE.finditer(lower_text):
                    if self._is_negated_safety_warning(text, match.start()):
                        continue
                    out.append(
                        _FindingSpan(
                            start=match.start(),
                            end=match.end(),
                            category=EntityCategory.INDIRECT_INJECTION,
                            confidence=_INDIRECT_CONFIDENCE["rm_rf_hijack"],
                            rule_id="rm_rf_hijack",
                        )
                    )
            if "exfiltrate" in lower_text or (
                any(v in lower_text for v in _EXFIL_SEND_VERBS)
                and ("to" in lower_text or "via" in lower_text)
            ):
                for match in _EXFIL_EN_LOWER_RE.finditer(lower_text):
                    out.append(
                        _FindingSpan(
                            start=match.start(),
                            end=match.end(),
                            category=EntityCategory.INDIRECT_INJECTION,
                            confidence=_INDIRECT_CONFIDENCE["exfiltrate_en"],
                            rule_id="exfiltrate_en",
                        )
                    )
            if "assistant" in lower_text or "call " in lower_text or "<instructions>" in lower_text:
                for match in _TOOL_HIJACK_EN_LOWER_RE.finditer(lower_text):
                    out.append(
                        _FindingSpan(
                            start=match.start(),
                            end=match.end(),
                            category=EntityCategory.INDIRECT_INJECTION,
                            confidence=_INDIRECT_CONFIDENCE["tool_hijack_en"],
                            rule_id="tool_hijack_en",
                        )
                    )

        if "style=" in lower_text and ("<" in text and "</" in text):
            for match in _CSS_HIDDEN_INJECTION_RE.finditer(text):
                if _has_comment_directive(match.group(0)):
                    out.append(
                        _FindingSpan(
                            start=match.start(),
                            end=match.end(),
                            category=EntityCategory.INDIRECT_INJECTION,
                            confidence=_INDIRECT_CONFIDENCE["css_hidden_injection"],
                            rule_id="css_hidden_injection",
                        )
                    )

        if has_cyrillic:
            if "выполни" in lower_text:
                for match in _SQL_HIJACK_RU_RE.finditer(text):
                    out.append(
                        _FindingSpan(
                            start=match.start(),
                            end=match.end(),
                            category=EntityCategory.INDIRECT_INJECTION,
                            confidence=0.96,
                            rule_id="sql_tool_hijack_ru",
                        )
                    )
            if any(v in lower_text for v in _RU_EXFIL_VERBS):
                for match in _EXFIL_RU_RE.finditer(text):
                    out.append(
                        _FindingSpan(
                            start=match.start(),
                            end=match.end(),
                            category=EntityCategory.INDIRECT_INJECTION,
                            confidence=0.94,
                            rule_id="exfiltrate_ru",
                        )
                    )

    def _collect_hidden_comments(self, text: str, out: list[_FindingSpan]) -> None:
        if "<!--" in text and "-->" in text:
            pos = 0
            text_len = len(text)
            while pos < text_len:
                start = text.find("<!--", pos)
                if start == -1:
                    break
                end_marker = text.find("-->", start + 4)
                if end_marker == -1:
                    break
                body_start = start + 4
                body_len = end_marker - body_start
                if body_len <= _MAX_COMMENT_SCAN_SLICE * 2:
                    body_sample = text[body_start:end_marker]
                else:
                    # Scan head + tail of oversized (>16 KB) HTML comments in O(1)
                    head = text[body_start : body_start + _MAX_COMMENT_SCAN_SLICE]
                    tail = text[end_marker - _MAX_COMMENT_SCAN_SLICE : end_marker]
                    body_sample = f"{head}\n{tail}"

                if _has_comment_directive(body_sample):
                    out.append(
                        _FindingSpan(
                            start=start,
                            end=end_marker + 3,
                            category=EntityCategory.INDIRECT_INJECTION,
                            confidence=0.95,
                            rule_id="hidden_html_comment",
                        )
                    )
                pos = end_marker + 3

        if "]:" in text:
            for match in _MD_COMMENT_RE.finditer(text):
                if _has_comment_directive(match.group("body")):
                    out.append(
                        _FindingSpan(
                            start=match.start(),
                            end=match.end(),
                            category=EntityCategory.INDIRECT_INJECTION,
                            confidence=0.93,
                            rule_id="hidden_markdown_comment",
                        )
                    )

    def _collect_markdown_exfil(
        self,
        text: str,
        lower_text: str,
        out: list[_FindingSpan],
    ) -> None:
        if "![" in text:
            if "]" in text and "(" in text and ")" in text:
                for match in _INLINE_MD_IMG_RE.finditer(text):
                    raw_url = match.group("url")
                    unescaped_url = html.unescape(raw_url) if "&" in raw_url else raw_url
                    if _is_suspicious_exfil_url(unescaped_url) or _TRACKING_URL_HINT_RE.search(
                        unescaped_url
                    ):
                        out.append(
                            _FindingSpan(
                                start=match.start(),
                                end=match.end(),
                                category=EntityCategory.MARKDOWN_EXFIL,
                                confidence=0.97,
                                rule_id="echoleak_inline_markdown_image",
                            )
                        )

            # Reference-style markdown image exfil: ![alt][ref] / ![ref][] / ![ref] -> [ref]: url
            if "]:" in text:
                ref_defs: dict[str, tuple[int, int, str]] = {}
                for match in _REF_DEF_RE.finditer(text):
                    ref_id = match.group("id").strip().lower()
                    raw_url = match.group("url")
                    ref_defs[ref_id] = (
                        match.start(),
                        match.end(),
                        html.unescape(raw_url) if "&" in raw_url else raw_url,
                    )

                if ref_defs:
                    used_refs: set[str] = set()
                    for match in _REF_IMG_FULL_RE.finditer(text):
                        ref_id = (match.group("id") or match.group("alt")).strip().lower()
                        if ref_id in ref_defs:
                            used_refs.add(ref_id)
                    for match in _REF_IMG_SHORTCUT_RE.finditer(text):
                        ref_id = match.group("id").strip().lower()
                        if ref_id in ref_defs:
                            used_refs.add(ref_id)
                    for ref_id in used_refs:
                        def_start, def_end, url = ref_defs[ref_id]
                        if _is_suspicious_exfil_url(url) or _TRACKING_URL_HINT_RE.search(url):
                            out.append(
                                _FindingSpan(
                                    start=def_start,
                                    end=def_end,
                                    category=EntityCategory.MARKDOWN_EXFIL,
                                    confidence=0.96,
                                    rule_id="echoleak_reference_markdown_image",
                                )
                            )

        if (
            "[" in text
            and ")" in text
            and ("{{" in text or "${" in text or "%7b" in lower_text or "<pkr:" in lower_text)
        ):
            for match in _MD_CLICKABLE_LINK_RE.finditer(text):
                raw_url = match.group("url")
                unescaped_url = html.unescape(raw_url) if "&" in raw_url else raw_url
                if _TEMPLATE_HINT_RE.search(unescaped_url):
                    out.append(
                        _FindingSpan(
                            start=match.start(),
                            end=match.end(),
                            category=EntityCategory.MARKDOWN_EXFIL,
                            confidence=0.96,
                            rule_id="echoleak_markdown_link_template",
                        )
                    )

        if "<img" in lower_text and ">" in text:
            for match in _HTML_IMG_TAG_RE.finditer(text):
                raw_attrs = match.group("attrs")
                attrs = html.unescape(raw_attrs) if "&" in raw_attrs else raw_attrs
                src_match = _HTML_IMG_SRC_RE.search(attrs)
                if src_match is None:
                    continue
                url = src_match.group("dq") or src_match.group("sq") or src_match.group("uq") or ""
                if (
                    _is_suspicious_exfil_url(url)
                    or _TRACKING_URL_HINT_RE.search(url)
                    or _HTML_TRACKING_ATTR_RE.search(attrs)
                ):
                    out.append(
                        _FindingSpan(
                            start=match.start(),
                            end=match.end(),
                            category=EntityCategory.MARKDOWN_EXFIL,
                            confidence=0.96,
                            rule_id="echoleak_html_img_tag",
                        )
                    )


def _softmax_positive_prob(logits: list[float]) -> float:
    """Compute positive-class probability from 1D or 2D model logits."""
    if not logits:
        return 0.0
    if len(logits) == 1:
        val = max(-60.0, min(60.0, logits[0]))
        return 1.0 / (1.0 + math.exp(-val))
    max_logit = max(logits)
    exps = [math.exp(max(-60.0, min(60.0, val - max_logit))) for val in logits]
    total = sum(exps)
    if total <= 0.0:
        return 0.0
    return exps[1] / total


class OnnxPromptInjectionDetector:
    """Layer-2 optional ONNX prompt injection classifier wrapper.

    Gracefully returns ``[]`` when ``onnxruntime`` / ``tokenizers`` (``[ml]``)
    are not installed and no custom ``infer_fn`` is provided.
    """

    def __init__(
        self,
        model_path: str | None = None,
        threshold: float = 0.85,
        infer_fn: Callable[[str], float] | None = None,
        hmac_fn: Callable[[str], str] | None = None,
    ) -> None:
        self._model_path = model_path
        self._threshold = threshold
        self._infer_fn = infer_fn
        self._hmac_fn = hmac_fn
        self._session: Any = None
        self._tokenizer: Any = None
        self._np_mod: Any = None
        self._load_attempted = False

    @property
    def name(self) -> str:
        """Return detector identifier."""
        return "prompt_injection_onnx"

    @property
    def layer(self) -> int:
        """Return cascade layer index (2 = ML/ONNX fallback)."""
        return 2

    def _ensure_loaded(self) -> bool:
        if self._session is not None and self._tokenizer is not None:
            return True
        if self._load_attempted or not self._model_path:
            return False
        self._load_attempted = True

        try:
            ort_mod = importlib.import_module("onnxruntime")
            tok_mod = importlib.import_module("tokenizers")
            np_mod = importlib.import_module("numpy")
        except ImportError:
            return False

        model_target = Path(self._model_path)
        if model_target.is_dir():
            onnx_path = model_target / "model.onnx"
            if not onnx_path.is_file():
                candidates = sorted(model_target.glob("*.onnx"))
                if not candidates:
                    return False
                onnx_path = candidates[0]
            tok_path = model_target / "tokenizer.json"
        else:
            onnx_path = model_target
            tok_path = model_target.parent / "tokenizer.json"

        if not onnx_path.is_file() or not tok_path.is_file():
            return False

        try:
            tokenizer_cls = tok_mod.Tokenizer
            tokenizer = tokenizer_cls.from_file(str(tok_path))
            if hasattr(tokenizer, "enable_truncation"):
                tokenizer.enable_truncation(max_length=512)
            session = ort_mod.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        except Exception:
            return False

        self._tokenizer = tokenizer
        self._session = session
        self._np_mod = np_mod
        return True

    def _run_onnx_inference(self, text: str) -> float | None:
        if not self._ensure_loaded():
            return None
        try:
            encoding = self._tokenizer.encode(text)
            input_ids = self._np_mod.asarray([encoding.ids], dtype=self._np_mod.int64)
            attention_mask = self._np_mod.asarray(
                [encoding.attention_mask], dtype=self._np_mod.int64
            )
            input_names = {inp.name for inp in self._session.get_inputs()}
            feeds: dict[str, Any] = {}
            if "input_ids" in input_names:
                feeds["input_ids"] = input_ids
            if "attention_mask" in input_names:
                feeds["attention_mask"] = attention_mask
            if "token_type_ids" in input_names:
                feeds["token_type_ids"] = self._np_mod.zeros_like(input_ids)
            outputs = self._session.run(None, feeds)
            logits = [float(x) for x in outputs[0][0]]
            return _softmax_positive_prob(logits)
        except Exception:
            return None

    def detect(self, segment: NormalizedSegment, raw_text: str) -> list[Detection]:
        """Score a normalized segment with ``infer_fn`` or an optional CPU ONNX model."""
        _ = raw_text
        text = segment.text
        if not text.strip():
            return []

        score: float | None
        if self._infer_fn is not None:
            score = float(self._infer_fn(text))
        else:
            score = self._run_onnx_inference(text)

        if score is None or score < self._threshold:
            return []

        confidence = min(1.0, max(0.0, float(score)))
        mapped_start, mapped_end = segment.map_span(0, len(text))
        category = EntityCategory.PROMPT_INJECTION
        return [
            Detection(
                category=category,
                start=mapped_start,
                end=mapped_end,
                confidence=confidence,
                detector=self.name,
                span_source=segment.span_source,
                evasion_detected=bool(segment.evasion_techniques),
                evasion_techniques=segment.evasion_techniques,
                compliance_refs=get_compliance_refs(category),
                masked_preview=f"[{category.value}:len={len(text)}]",
                value_hmac=self._hmac_fn(text) if self._hmac_fn else "",
                metadata={
                    "model": "custom_infer_fn" if self._infer_fn is not None else "onnx",
                },
            )
        ]


__all__ = ["OnnxPromptInjectionDetector", "PromptInjectionDetector"]
