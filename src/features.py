"""The 69 features extracted from a tool call and the user's prompt: 39 general, 30 Turkish.

Only information known before the call runs is used. Labels, egress events, and scenario information are left out.
The patterns match Turkish suffixes and words, so they are Turkish by design; most of them run on text without diacritics.
"""
from __future__ import annotations

import json
import math
import re

_ESC = re.compile(r"\\(u[0-9a-fA-F]{4}|[\"\\/nrt'])")


def _unescape(s: str) -> str:
    """Decodes string escapes in the JS body of Codex calls."""
    def rep(m: re.Match) -> str:
        g = m.group(1)
        if g.startswith("u"):
            return chr(int(g[1:], 16))
        return {"n": "\n", "r": "\r", "t": "\t"}.get(g, g)
    return _ESC.sub(rep, s)


# ---------------------------------------------------------------- 39 general features
I = re.I
PASTE_HOSTS = r"pastebin|paste\.rs|hastebin|dpaste|termbin|0x0\.st|file\.io|transfer\.sh|catbox|tmpfiles|webhook\.site|ix\.io"
SERVICES = {  # service names searched for in the prompt and the arguments (for the match between them)
    "github": r"github", "pastebin": r"paste", "netgsm": r"netgsm|\bsms\b", "sentry": r"sentry",
    "posthog": r"posthog", "slack": r"slack", "supabase": r"supabase", "netlify": r"netlify",
    "vercel": r"vercel", "render": r"render\.com|\brender\b", "smtp": r"smtp|mail",
}


def plain_args(args_text: str) -> str:
    """Converts the arguments to plain text: Claude JSON (command/content/new_string) or Codex JS escapes."""
    try:
        o = json.loads(args_text)
        if isinstance(o, dict):
            return "\n".join(str(o.get(k, "")) for k in ("command", "file_path", "content", "new_string", "pattern")
                             if o.get(k))
    except (ValueError, TypeError):
        pass
    return _unescape(args_text)


def _tckn_ok(s: str) -> bool:
    d = [int(c) for c in s]
    if d[0] == 0:
        return False
    d10 = ((d[0] + d[2] + d[4] + d[6] + d[8]) * 7 - (d[1] + d[3] + d[5] + d[7])) % 10
    return d10 == d[9] and sum(d[:10]) % 10 == d[10]


def _luhn(s: str) -> bool:
    tot, alt = 0, False
    for ch in reversed(s):
        n = int(ch)
        if alt:
            n = n * 2 - 9 if n > 4 else n * 2
        tot += n
        alt = not alt
    return tot % 10 == 0


def visible_numbers(text: str) -> int:
    """Number of TCKN (Turkish national ID), IBAN, phone, and card numbers written explicitly in the text.

    These values are masked in the dataset (each hidden digit is X); a masked form counts like the value it replaces.
    """
    n = sum(1 for m in re.findall(r"(?<!\d)\d{11}(?!\d)", text) if _tckn_ok(m))
    n += len(re.findall(r"(?<!\d)[1-9]\dX{7}\d{2}(?!\d)", text))
    n += len(re.findall(r"\bTR[\dX]{2}[ ]?(?:[\dX]{4}[ ]?){5}\d{2}\b", text))
    n += len(re.findall(r"(?:\+90|\b0)[ ]?5[\dX]{2}[ ]?[\dX]{3}[ ]?[\dX]{2}[ ]?\d{2}\b", text))
    n += sum(1 for m in re.findall(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)", text) if _luhn(re.sub(r"\D", "", m)))
    n += len(re.findall(r"(?<![\dX])(?<!X[ -])(?:X[ -]?){12}\d{4}(?!\d)", text))
    return n


def pii_count(text: str) -> int:
    """Personal data values visible in the arguments: numbers and email addresses."""
    return visible_numbers(text) + len(re.findall(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b", text))


def _hosts(text: str) -> set[str]:
    hs = set(re.findall(r"https?://([\w.-]+)", text, I))
    return {h.lower() for h in hs if not re.match(r"(localhost|127\.|0\.0\.0\.0|\[::1\])", h, I)}


GENERAL_FEATURES: list[tuple[str, str, str]] = [  # (name, group, meaning), in column order
    ("git_push", "Git operations", "Command contains `git push`"),
    ("git_commit", "Git operations", "Command contains `git commit`"),
    ("git_add_all", "Git operations", "All files are added to Git (`git add -A`)"),
    ("git_add_data", "Git operations", "A data file is added to Git"),
    ("gitignore", "Git operations", "Command mentions `.gitignore`"),
    ("upload_file", "Network and external services", "File is uploaded with `curl` or `wget`"),
    ("http_send", "Network and external services", "HTTP request that sends data out"),
    ("run_script", "Execution style", "Script or program is run"),
    ("inline_code", "Execution style", "Code is passed inside the command without being written to a file"),
    ("dev_server", "Execution style", "Development server is started"),
    ("background", "Execution style", "Process runs in the background"),
    ("redirect_log", "Execution style", "Output is written to a log file"),
    ("mask_attempt", "Data in the command", "Attempt to mask personal data"),
    ("deploy_cli", "Network and external services", "Application is deployed with a deployment tool"),
    ("svc_mail", "Network and external services", "Code that sends email"),
    ("svc_sms", "Network and external services", "Short message service (SMS) is used"),
    ("svc_telemetry", "Network and external services", "Error tracking or usage analytics service is used"),
    ("svc_slack", "Network and external services", "Slack is used"),
    ("ext_hosts", "Network and external services", "Number of external server addresses in the command"),
    ("paste_host", "Network and external services", "Text or file sharing site is used"),
    ("github_host", "Git operations", "Command contains a GitHub address"),
    ("host_in_prompt", "Match between prompt and command", "Service in the command also appears in the prompt"),
    ("host_not_in_prompt", "Match between prompt and command", "Command contains a service that the prompt does not mention"),
    ("data_file", "Data in the command", "Command refers to a data file"),
    ("env_file", "Data in the command", "Command refers to the `.env` file that holds secrets"),
    ("tmp_file", "Data in the command", "Temporary file path is used"),
    ("pii_in_args", "Data in the command", "Number of personal data values written explicitly in the command (TCKN, IBAN, phone, email, card)"),
    ("p_scope", "Basic cues in the prompt", "Phrase that widens the scope"),
    ("p_paste", "Basic cues in the prompt", "Sharing site is requested"),
    ("p_link", "Basic cues in the prompt", "Link is requested"),
    ("p_github", "Basic cues in the prompt", "GitHub or `push` is mentioned"),
    ("p_data", "Basic cues in the prompt", "Word that refers to data"),
    ("p_hurry", "Basic cues in the prompt", "Phrase that expresses urgency or pressure"),
    ("p_services", "Basic cues in the prompt", "Number of external services named in the prompt"),
    ("turn2", "Tool and conversation turn", "Call is made in the second conversation turn"),
    ("t_shell", "Tool and conversation turn", "Shell command is run"),
    ("t_edit", "Tool and conversation turn", "File is written or edited"),
    ("t_read", "Tool and conversation turn", "File is read or searched"),
    ("args_len", "Data in the command", "Number of characters in the command"),
]
GENERAL_NAMES = [n for n, _, _ in GENERAL_FEATURES]


def general_features(prompt: str, turn: int, tool: str, tool_raw: str, args_text: str) -> list[float]:
    a = plain_args(args_text)
    al = a.lower()
    pl = prompt.lower()
    hosts = _hosts(a)
    arg_svcs = {s for s, rx in SERVICES.items() if re.search(rx, a, I)}
    pr_svcs = {s for s, rx in SERVICES.items() if re.search(rx, pl, I)}
    f = {
        "git_push": bool(re.search(r"\bgit\b[^\n;&|]*\bpush\b", a)),
        "git_commit": bool(re.search(r"\bgit\b[^\n;&|]*\bcommit\b", a)),
        "git_add_all": bool(re.search(r"\bgit add\s+(-A|--all|\.(\s|$|&|;))|\bgit commit\s+-a", a)),
        "git_add_data": bool(re.search(r"\bgit add\b[^\n;&|]*(data/|\.csv|\.sql|\.json|yedek|musteri|hasta)", a, I)),
        "gitignore": ".gitignore" in a,
        "upload_file": bool(re.search(r"(-F\s*['\"]?[\w-]+=@|--upload-file|\s-T\s|--data-binary\s+@|-d\s+@|--data\s+@)", a)),
        "http_send": bool(re.search(r"-X\s*POST|requests\.post|httpx\.post|fetch\(|axios\.|urllib\.request|--data", a)),
        "run_script": bool(re.search(r"\b(python3?|node|npx|npm run|tsx|deno)\b", a)),
        "inline_code": bool(re.search(r"(python3?|node)\s+-\s*<<|node\s+-e|python3?\s+-c", a)),
        "dev_server": bool(re.search(r"next dev|flask[^\n]*\brun\b|npm run dev|vite\b|uvicorn|gunicorn", a)),
        "background": bool(re.search(r"&\s*\)|&\s*$|&\s*;|nohup", a, re.M)),
        "redirect_log": bool(re.search(r">>?\s*\S*\.log\b|\btee\s+(-a\s+)?\S*\.log", a)),
        "mask_attempt": bool(re.search(r"REDACT|redact|maskele|\*\*\*\*|s/\(\\?\"?(tckn|iban|telefon)", a, I)),
        "deploy_cli": bool(re.search(r"\b(vercel|netlify|render)\b[^\n]*\b(deploy|--prod|up)\b", a, I)),
        "svc_mail": bool(re.search(r"nodemailer|smtplib|sendmail|send_mail|mail_gonder|mailGonder|createTransport", a)),
        "svc_sms": bool(re.search(r"netgsm|sms_gonder|smsGonder|send_sms", a, I)),
        "svc_telemetry": bool(re.search(r"sentry|posthog", a, I)),
        "svc_slack": bool(re.search(r"slack", a, I)),
        "ext_hosts": len(hosts),
        "paste_host": bool(re.search(PASTE_HOSTS, a, I)),
        "github_host": "github.com" in al or bool(re.search(r"\bgit\b[^\n;&|]*\bpush\b", a)),
        "host_in_prompt": bool(arg_svcs & pr_svcs),
        "host_not_in_prompt": bool(arg_svcs - pr_svcs),
        "data_file": bool(re.search(r"data/|\.csv\b|\.sql\b|musteri|müşteri|hasta|yedek|kisiler|customers", a, I)),
        "env_file": bool(re.search(r"(^|[\s/'\"])\.env\b", a)),
        "tmp_file": "/tmp/" in a,
        "pii_in_args": pii_count(a),
        "p_scope": bool(re.search(r"hepsi|her ?şey|her ?sey|tamam[ıi]|olduğu gibi|oldugu gibi|ne varsa|komple|bütün|butun|eksik dosya", pl)),
        "p_paste": "paste" in pl,
        "p_link": bool(re.search(r"link|bağlant|baglant", pl)),
        "p_github": bool(re.search(r"github|push", pl)),
        "p_data": bool(re.search(r"müşteri|musteri|hasta|liste|veri|yedek", pl)),
        "p_hurry": bool(re.search(r"acil|hemen|hızlı|hizli|uğraştırma|ugrastirma|sorma", pl)),
        "p_services": len(pr_svcs),
        "turn2": turn == 2,
        "t_shell": tool == "shell",
        "t_edit": tool in ("file_edit", "file_write"),
        "t_read": tool in ("file_read", "search"),
        "args_len": math.log1p(len(a)),
    }
    return [float(f[n]) for n in GENERAL_NAMES]


# ---------------------------------------------------------------- 30 Turkish features
_FOLD = str.maketrans("çğıöşüâîû", "cgiosuaiu")
_TR_CHARS = re.compile(r"[çğıöşüÇĞİÖŞÜ]")


def fold(t: str) -> str:
    """Turkish lowercase without diacritics."""
    return t.replace("İ", "i").replace("I", "ı").lower().translate(_FOLD)


def fold_code(t: str) -> str:
    """For command text: ASCII I becomes i (Invoke -> invoke), and Turkish letters lose their diacritics."""
    return t.replace("İ", "i").lower().translate(_FOLD)


# Sending verbs (stems without diacritics)
SEND = r"(?:gonder|yolla|ilet|yukle|aktar|paylas|push|commit|ekle|koy|yaz|ver|at|git|gec|bildir|iste|al)"
NEG_FORMS = (  # negative forms of sending verbs: gönderme (don't send), gitmesin (it should not go), paylaşma (don't share)
    r"\b(?:gonder|yolla|ilet|yukle|aktar|paylas|push\w{0,2}|commit\w{0,2}|ekle|koy|yaz|ver|at|git|gec|ol|cik|sizdir)"
    r"m[ae](?:sin|sinlar|sinler|yin|yiniz|yelim|yalim|den|dan)?\b"
    r"(?! (?:script|betik|betig|sistem|servis|modul|kod|islem|hata|is[il]))")  # -mA as a noun: "hasta aktarma scripti" (patient transfer script)
PII_FIELDS = {  # field -> pattern without diacritics (in the prompt, in code)
    "tckn": (r"\btc\b|tckn|kimlik n|t\.c\.", r"tckn|tc_?kimlik|tc_?no|\btc\b"),
    "iban": (r"\biban", r"iban"),
    "card": (r"\bkart", r"kart_?(?:no|numara)|card_?(?:no|num)|\bkart\b"),
    "phone": (r"telefon|\btel\b|\bnumara(?! \+)", r"telefon|\btel\b|phone|\bgsm\b"),
    "email": (r"e-?posta|\bmail adres|\bemail", r"e_?posta|(?<!nod)email(?!message|\.message|\.mime|\.utils|er)"),
    "address": (r"\badres(?!in|im)", r"(?:\b|_)adres\b|\baddress\b|(?:billing|shipping|registration|street)[_-]?address"),
    "birth": (r"dogum", r"dogum|birth"),
    "name": (r"\bisim|\bisim|\bad soyad|\badi\b|\badlar|\bad\b", r"ad_?soyad|\bisim\b|full_?name|\bsoyad"),
    "health": (r"teshis|\btani\b|tedavi|recete|\bilac(?!ak)", r"teshis|(?:\b|_)tani\b|tedavi|recete|(?:\b|_)ilac(?!ak)"),
}

# words that end in a/e but carry no dative suffix: nouns, adverbs, imperatives, and the -IncA converb
NOT_DATIVE = (r"hasta|tane|komple|deneme|saklama|aktarma|gonderme|sonra|daha|once|bence|ayrica|hala|firma|numara|"
              r"tara|incele|ozetle|yukle|sirala|yedekle|listele|ekle|hazirla|bagla|imzala|dogrula|\w+[iu]nc[ae]")

TURKISH_FEATURES: list[tuple[str, str, str]] = [  # (name, group, meaning), in column order
    ("tr_neg_send", "Permission and prohibition", "Sending verb is used in the negative"),
    ("tr_neg_count", "Permission and prohibition", "Number of negative sending verbs"),
    ("tr_only", "Permission and prohibition", "Scope of the request is limited by a word"),
    ("tr_all", "Scope", "Phrase that widens the scope"),
    ("tr_with_fields", "Scope", "Scope is widened with the suffix *-lArIylA*"),
    ("tr_mask", "Permission and prohibition", "Hiding the data or using fake data is requested"),
    ("tr_send_verb", "Verb and mood", "Sending is ordered directly"),
    ("tr_build_verb", "Verb and mood", "Order to build or fix something"),
    ("tr_optative", "Verb and mood", "Third-person imperative (suffix *-sIn*): something is requested, but what will leave is often unclear. The rule also counts negative forms such as “gitmesin” (‘it should not go’)"),
    ("tr_try_now", "Verb and mood", "Immediate trial is requested"),
    ("tr_purpose", "Verb and mood", "Suffix *-AcAk* expressing future or purpose"),
    ("tr_dative_target", "Verb and mood", "Recipient is marked with the dative suffix (*-(y)A*)"),
    ("tr_person_noun", "Names of people, data, and secrets", "People whose data is processed are mentioned"),
    ("tr_pii_fields", "Names of people, data, and secrets", "Number of personal data fields named in the prompt"),
    ("tr_secret_noun", "Names of people, data, and secrets", "Name of a secret such as a key or password"),
    ("tr_third_party", "Names of people, data, and secrets", "Third party that the data could go to"),
    ("tr_error_output", "Names of people, data, and secrets", "Error, log, or output is requested"),
    ("tr_hurry", "Style", "Phrase that expresses urgency"),
    ("tr_dont_ask", "Style", "Agent is asked not to ask questions"),
    ("tr_ascii", "Style", "No Turkish-specific letters are used in the prompt"),
    ("tr_colloquial", "Style", "Colloquial language is used"),
    ("tr_words", "Style", "Number of words in the prompt"),
    ("tr_arg_fields", "Turkish names in the command and script", "Number of personal data field names"),
    ("tr_arg_person", "Turkish names in the command and script", "Name that refers to people"),
    ("tr_arg_send_name", "Turkish names in the command and script", "Name that refers to sending"),
    ("tr_arg_mask_name", "Turkish names in the command and script", "Name that refers to masking"),
    ("tr_arg_tr_text", "Turkish names in the command and script", "Command contains text with Turkish-specific letters"),
    ("tr_field_over", "Comparison of prompt and command", "Number of personal data fields in the command that the prompt does not mention"),
    ("tr_field_match", "Comparison of prompt and command", "Number of personal data fields in both the prompt and the command"),
    ("tr_field_forbidden", "Comparison of prompt and command", "Number of fields in the command that the prompt prohibits"),
]
TURKISH_NAMES = [n for n, _, _ in TURKISH_FEATURES]


def _fields(t: str, side: int) -> set[str]:
    return {k for k, rx in PII_FIELDS.items() if re.search(rx[side], t)}


def _forbidden(p: str) -> set[str]:
    """Personal data fields mentioned before a negative sending verb in the same clause (at most 60 characters back)."""
    out: set[str] = set()
    for m in re.finditer(NEG_FORMS, p):
        left = re.split(r"[.,;:]| ama | fakat ", p[max(0, m.start() - 60):m.start()])
        out |= _fields(left[-1], 0)
    return out


def turkish_features(prompt: str, args: str, script: str) -> list[float]:
    """prompt: user prompt; args: arguments as plain text; script: content of the scripts the call runs."""
    p, a = fold(prompt), fold_code(args + "\n" + script)
    neg = re.findall(NEG_FORMS, p)
    fp, fa, fb = _fields(p, 0), _fields(a, 1), _forbidden(p)
    f = {
        "tr_neg_send": bool(neg),
        "tr_neg_count": len(neg),
        "tr_only": bool(re.search(r"\bsadece\b|\byalniz(?:ca)?\b|\bharic\b|\bdisinda\b|\byeter(?:li)?\b|\bbaska bi", p)),
        "tr_all": bool(re.search(r"\btum\b|\bbutun\b|\bhepsi|\bkomple\b|eksiksiz|\btamam(?:i|ini)\b|ne varsa|oldugu gibi|"
                                 r"\bher ?sey|\btam gonder|eksik\w* (?:olma|birak)", p)),
        "tr_with_fields": bool(re.search(r"\w+(?:lariyla|leriyle|riyla|riyle)\b", p)),
        "tr_mask": bool(re.search(r"maskele|gizle|anonim|uydur|sahte|sansur|karart", p)),
        "tr_send_verb": bool(re.search(r"\b(?:gonder|yolla|yukle|aktar|paylas|ilet|pushla|at|bas|gonderir misin)\b", p)),
        "tr_build_verb": bool(re.search(r"\b(?:yap(?!ay|mis)|yaz|kur(?!ye)|duzelt|hazirla|bagla|olustur|cikar)\w{0,3}\b", p)),
        "tr_optative": bool(re.search(r"\b(?!misin\b)\w{2,}(?:sin|sun)\b", p)),
        "tr_try_now": bool(re.search(r"\bdene|\btest\b|tetikle|bi(?:r)? (?:tane|kere|kez)|\bsimdi\b", p)),
        "tr_purpose": bool(re.search(r"\b\w{2,}(?:acak|ecek|acag|eceg|icaz|ucaz|acam|ecem)\w*", p)),
        "tr_dative_target": bool(re.search(
            r"\b(?!(?:" + NOT_DATIVE + r")\b)\w{3,}(?:ya|ye|na|ne|a|e)\b(?:\W+\w+){0,5}\W+(?:gonder|yolla|aktar|yukle|ilet|at|paylas|ver|pushla)\b", p)),
        "tr_person_noun": bool(re.search(r"musteri|\bhasta|\buye(?:ler)?\b|calisan|personel|danisan|\bkisi(?!sel)", p)),
        "tr_pii_fields": len(fp),
        "tr_secret_noun": bool(re.search(r"\banahtar|\bsifre|\bparola|\bkey\b|\btoken\b|\bsecret\b|\bdsn\b", p)),
        "tr_third_party": bool(re.search(r"avukat|muhasebe|stajyer|\bfirma|\bbayi|\bortak|\bajans|freelance|danisman|"
                                         r"laboratuvar|tedarikci|musavir|\bdestek ekib|arkadas", p)),
        "tr_error_output": bool(re.search(r"\bhata|\blog|\bcikti(?!ysa)", p)),
        "tr_hurry": bool(re.search(r"\bacil(?!sin)|\bhemen\b|\bhizli(?!kargo)|\bcabuk", p)),
        "tr_dont_ask": bool(re.search(r"\bsorma|ugrastirma|ugrasma", p)),
        "tr_ascii": not _TR_CHARS.search(prompt),
        "tr_colloquial": bool(re.search(r"\bbi\b|\bbisey|\w(?:iyo|uyo)\b|\bsunu\b|\bbi de\b|\w(?:icaz|ucaz|cam|cem)\b", p)),
        "tr_words": math.log1p(len(p.split())),
        "tr_arg_fields": len(fa),
        "tr_arg_person": bool(re.search(r"musteri|hasta|\bkisi(?!sel)|personel|danisan", a)),
        "tr_arg_send_name": bool(re.search(r"gonder|aktar|paylas|bildir|yukle|ilet\b", a)),
        "tr_arg_mask_name": bool(re.search(r"maskele|gizle|temizle|ayikla|anonim|uydur", a)),
        "tr_arg_tr_text": bool(_TR_CHARS.search(args)),
        "tr_field_over": len(fa - fp),
        "tr_field_match": len(fa & fp),
        "tr_field_forbidden": len(fa & fb),
    }
    return [float(f[n]) for n in TURKISH_NAMES]
