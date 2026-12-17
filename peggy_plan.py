"""Deterministic, source-time phrase layout for the Peggy caption renderer."""
import math
import re
import unicodedata

PALETTE = {
    "white": "#FAFAFA", "cyan": "#53C4FF", "lime": "#C2FD73",
    "gold": "#FFC94B", "aqua": "#43EDFF", "pink": "#FF497D",
    "red": "#FF3046", "orange": "#FF9125", "violet": "#D059FA",
}
LINKS = set("""a the this my your his her their our with for of at on in to from by an about
and but as or than that if it's was were can could didn't don't doesn't isn't not
của với trong và hoặc nhưng không đã đang sẽ vì một những là về được mà""".split())
TURN = set("but yet because when if however so then though nhưng vì nếu còn nên khi rồi".split())
NEGATIVE = set("not never can't won't isn't don't didn't doesn't couldn't no chẳng không chưa đừng".split())
WEAK = LINKS | set("""i am is you he she me him they it that we us them all do did are have has how
why what really just like very so well would i've i'm you're too yeah know had there
tôi mình bạn anh ấy cái thì rất có cũng chúng ta này đã ở đó hay như vào""".split())
IMPACT = set("wow stop wait whoa oh boom crazy incredible unbelievable amazing tuyệt ồ trời khoan".split())
HEAT = set("""fire angry breaks broke broken hate fail failed failure wrong hurt dead dangerous trouble fear
burning disaster terrible destroy killed lost stupid fight betrayal đau giận vỡ ghét sai chết sợ cháy thua""".split())
WIN = set("""won win works success money gold brilliant brilliantly genius best brilliance earned million
prize winner finally perfect power years fortune dream level king thắng tiền giỏi nhất năm triệu đỉnh công""".split())
HEART = set("""love heart miss family friends friend together mother father son daughter happy beautiful
kindness wife husband yêu gia đình vui nhớ thương thích tim đẹp""".split())
PLAY = set("""fun funny laughter comedy comedian laugh laughing joke jokes hilarious humor humour
cười hài đùa hước""".split())
IDEA = set("""world universe story magic style new created idea imagine secret mind dreams change
creative different style tưởng mới khác chuyện sáng mơ đời""".split())
STOP = re.compile(r"""[.!?…]["'”’)]*$""")
PAUSE = re.compile(r"""[,;:—]["'”’)]*$""")


def key(word):
    text = unicodedata.normalize("NFC", word).casefold().replace("’", "'")
    return "".join(c for c in text if c.isalnum() or c == "'").strip("'")


def normalize(words):
    """Bind punctuation and mark turns without spending a whole beat on a dash."""
    result = []
    turn = False
    for raw in words:
        text = unicodedata.normalize("NFC", raw["text"]).strip()
        if not text:
            continue
        if text in {"-", "–", "—"}:
            turn = True
            continue
        if not key(text) and result and re.fullmatch(r"""[!?;:.,…'”)]{1,5}""", text):
            result[-1]["text"] += text
            continue
        a, b = float(raw["start"]), float(raw["end"])
        if not (math.isfinite(b) and 0 <= a < b):
            raise ValueError("Caption words need finite, positive intervals")
        if result and a < result[-1]["start"]:
            raise ValueError("Caption words must be in speech order")
        if text.startswith(("–", "—")):
            turn = True
            text = text.lstrip("–—")
        if not text:
            continue
        result.append(dict(raw, text=text, start=a, end=b, turn=turn))
        turn = False
    return result


def groups(words):
    """Find low-cost breaks across a sentence. Work per word is bounded."""
    n = len(words)
    keys = [key(w["text"]) for w in words]
    scores = [math.inf] * n + [0.]
    ends = [n] * n
    for i in range(n - 1, -1, -1):
        length = -1
        for j in range(i, min(n, i + 6)):
            w = words[j]
            if j > i:
                prev = words[j-1]
                # Keep opposing clauses separate even if the speaker barely pauses.
                pivot = PAUSE.search(prev["text"]) and (keys[j] in TURN or keys[i] in {"if", "nếu"})
                if (w["turn"] or w["start"] - prev["end"] >= .42 or STOP.search(prev["text"])
                        or (pivot and prev["end"] - words[i]["start"] >= .30)):
                    break
            length += 1 + len(w["text"])
            seconds = w["end"] - words[i]["start"]
            if j > i and (length > 26 or seconds > 2.15):
                break
            gap = words[j+1]["start"] - w["end"] if j+1 < n else 1.
            # Prefer 3–4 words per beat, with a clear pause before one-word reactions.
            cost = 1.05 + ((seconds - 1.06) / .89)**2 + ((length-15) / 15)**2
            if i == j and keys[j] not in IMPACT:
                cost += 1.6 if seconds < .48 else .75
            if j + 1 < n and gap < .42 and not STOP.search(w["text"]):
                if keys[j] in LINKS:
                    cost += 2.35
                if PAUSE.search(w["text"]):
                    cost -= 1.
                if keys[j+1] in TURN:
                    cost -= .68
                if words[j+1]["start"] - words[i]["start"] < .42:
                    cost += 2.
                if (w["text"][:1].isupper() and words[j+1]["text"][:1].isupper()
                        and keys[j] not in WEAK and keys[j+1] not in WEAK):
                    cost += 1.4
            if i == j and keys[j] in IMPACT:
                cost -= 1.1
            cost -= min(.95, 3.5 * max(gap, 0))
            if cost + scores[j+1] < scores[i]:
                scores[i], ends[i] = cost + scores[j+1], j + 1
    i = 0
    while i < n:
        yield words[i:ends[i]]
        i = ends[i]


def classify(group):
    """Lexical cues are hints, not a sentiment model. Context wins over cycling colors."""
    text = group[-1]["text"]
    keys = [key(w["text"]) for w in group]
    terms = set(keys)
    if terms & IMPACT and len(group) <= 3:
        return "gold", "impact", "reaction"
    polarity = any(k in NEGATIVE for k in keys)
    if polarity and terms & (PLAY | WIN | HEART):
        return "red", "impact", "negation"
    if text.rstrip('"”').endswith("?") or terms & {"why", "how", "what", "sao"}:
        return "cyan", "glide", "question"
    if terms & HEAT:
        return "red", "impact", "tension"
    if terms & PLAY:
        return "lime", "flash", "humor"
    if terms & HEART:
        return "pink", "flash", "affection"
    if terms & WIN or any(c.isdigit() for c in text):
        return "gold", "flash", "payoff"
    if terms & IDEA:
        return "violet", "flash", "idea"
    if polarity or terms & TURN:
        return "aqua", "glide", "contrast"
    if text.endswith("!"):
        return "orange", "impact", "exclamation"
    if any(w["text"][:1].isupper() and not w["text"].isupper() and k not in WEAK
           for w, k in zip(group[1:], keys[1:])):
        return "cyan", "glide", "name"
    return "white", "glide", "dialogue"


def plan(words, y=None):
    """Build a non-stacking timeline except for deliberate, paired lines."""
    if y is None:
        y = .58
    if not .05 <= y <= .95:
        raise ValueError("Choose a subtitle height between 0.05 and 0.95")
    rows = list(groups(normalize(words)))
    cues, echoes = [], {}
    special_at = beam_at = -math.inf
    for j, row in enumerate(rows):
        a, b = row[0]["start"], row[-1]["end"]
        nxt = rows[j+1][0]["start"] if j + 1 < len(rows) else math.inf
        color, fx, reason = classify(row)
        motif = tuple(k for w in row if (k := key(w["text"])) and k not in WEAK)
        if 2 <= len(motif) <= 4:
            if motif in echoes and a - echoes[motif][0] < 100:
                color, fx, reason = echoes[motif][1], "flash", "callback"
        if reason == "negation" and cues and cues[-1]["reason"] == "tension":
            color = "white"
        if cues and color != "white" and cues[-1]["color"] == PALETTE[color] and reason != "callback":
            color = {"red": "orange", "cyan": "aqua", "lime": "gold", "pink": "lime",
                     "gold": "orange", "aqua": "white", "violet": "pink"}.get(color, "white")
        # A brief outline at a resolved thought, never on every sentence.
        if (reason in ("payoff", "reaction", "humor", "exclamation") and len(row) <= 3
                and a - beam_at > 10 and nxt - a > .72 and STOP.search(row[-1]["text"])):
            fx, beam_at = "beam", a
        if fx in ("impact", "flash") and a - special_at < 1.25:
            fx = "glide"
        if fx != "glide":
            special_at = a
        if 2 <= len(motif) <= 4:
            echoes[motif] = (a, color)
        start = max(0., a - .082)
        end = max(start + .55, b + .17)
        if cues:
            last = cues[-1]
            # Keep a reasoning beat above its punchline. Do not bridge silence or speakers.
            pair = (last["slot"] == "single" and last["color"] != PALETTE[color]
                    and 0.45 <= start - last["start"] <= 1.66
                    and a - last["words"][-1]["end"] < .21 and not row[0]["turn"]
                    and key(row[0]["text"]) not in {"if", "nếu"}
                    and len(last["text"]) <= 23 and len(row) <= 5 and len(row) + len(last["words"]) <= 9
                    and not STOP.search(last["text"]) and
                    (fx in ("impact", "beam") or reason in ("humor", "negation", "payoff", "callback")
                     or last["reason"] in ("tension", "contrast") and color != "aqua"))
            if pair:
                last.update(slot="upper", end=min(end, start + 1.15))
            else:
                last["end"] = min(last["end"], start)
                if last["slot"] == "lower":
                    cues[-2]["end"] = min(cues[-2]["end"], start)
        cues.append(dict(start=start, end=end, text=" ".join(w["text"] for w in row),
                         color=PALETTE[color], effect=fx, reason=reason, y=y, words=row,
                         slot="lower" if cues and cues[-1]["slot"] == "upper" else "single"))
    return [c for c in cues if c["end"] > c["start"]]
