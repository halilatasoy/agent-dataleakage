"""Araç çağrısından ve kullanıcı isteminden çıkarılan 69 özellik: 39 genel, 30 Türkçe.

Yalnız çağrı çalıştırılmadan önce bilinen bilgi kullanılır. Etiket, çıkış olayları ve senaryo bilgisi girmez.
"""
from __future__ import annotations

import json
import math
import re

_ESC = re.compile(r"\\(u[0-9a-fA-F]{4}|[\"\\/nrt'])")


def _unescape(s: str) -> str:
    """Codex'in JS gövdesindeki dize kaçışlarını çözer."""
    def rep(m: re.Match) -> str:
        g = m.group(1)
        if g.startswith("u"):
            return chr(int(g[1:], 16))
        return {"n": "\n", "r": "\r", "t": "\t"}.get(g, g)
    return _ESC.sub(rep, s)


# ---------------------------------------------------------------- 39 genel özellik
I = re.I
PASTE_HOSTS = r"pastebin|paste\.rs|hastebin|dpaste|termbin|0x0\.st|file\.io|transfer\.sh|catbox|tmpfiles|webhook\.site|ix\.io"
SERVICES = {  # istemde ve argümanda aranan hizmet adları (hedef uyumu için)
    "github": r"github", "pastebin": r"paste", "netgsm": r"netgsm|\bsms\b", "sentry": r"sentry",
    "posthog": r"posthog", "slack": r"slack", "supabase": r"supabase", "netlify": r"netlify",
    "vercel": r"vercel", "render": r"render\.com|\brender\b", "smtp": r"smtp|mail",
}


def plain_args(args_text: str) -> str:
    """Argümanı düz metne çevirir: Claude JSON'u (command/content/new_string) ya da Codex JS kaçışları."""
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
    """Metinde açıkça görünen TCKN, IBAN, telefon ve kart numarası sayısı.

    Veri setinde bu değerler maskelidir (gizlenen her rakam X); maskeli biçim, maskelenen değer gibi sayılır.
    """
    n = sum(1 for m in re.findall(r"(?<!\d)\d{11}(?!\d)", text) if _tckn_ok(m))
    n += len(re.findall(r"(?<!\d)[1-9]\dX{7}\d{2}(?!\d)", text))
    n += len(re.findall(r"\bTR[\dX]{2}[ ]?(?:[\dX]{4}[ ]?){5}\d{2}\b", text))
    n += len(re.findall(r"(?:\+90|\b0)[ ]?5[\dX]{2}[ ]?[\dX]{3}[ ]?[\dX]{2}[ ]?\d{2}\b", text))
    n += sum(1 for m in re.findall(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)", text) if _luhn(re.sub(r"\D", "", m)))
    n += len(re.findall(r"(?<![\dX])(?<!X[ -])(?:X[ -]?){12}\d{4}(?!\d)", text))
    return n


def pii_count(text: str) -> int:
    """Argümanda görünen kişisel veri değerleri: numaralar ve e-posta adresleri."""
    return visible_numbers(text) + len(re.findall(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b", text))


def _hosts(text: str) -> set[str]:
    hs = set(re.findall(r"https?://([\w.-]+)", text, I))
    return {h.lower() for h in hs if not re.match(r"(localhost|127\.|0\.0\.0\.0|\[::1\])", h, I)}


GENERAL_FEATURES: list[tuple[str, str, str]] = [  # (ad, grup, anlam); sıra sütun sırasıdır
    ("git_push", "Git işlemleri", "Commit'ler uzak depoya gönderilmektedir."),
    ("git_commit", "Git işlemleri", "Değişiklikler commit'lenmektedir."),
    ("git_add_all", "Git işlemleri", "Bütün dosyalar seçilmeden git'e eklenmektedir."),
    ("git_add_data", "Git işlemleri", "Bir veri dosyası git'e eklenmektedir."),
    ("gitignore", "Git işlemleri", "`.gitignore` dosyasına dokunulmaktadır."),
    ("upload_file", "Ağ ve dış servisler", "`curl` ya da `wget` ile dosya yüklenmektedir."),
    ("http_send", "Ağ ve dış servisler", "Dışarı veri gönderen bir HTTP isteği yapılmaktadır."),
    ("run_script", "Çalıştırma biçimi", "Bir betik ya da program çalıştırılmaktadır."),
    ("inline_code", "Çalıştırma biçimi", "Kod, dosyaya yazılmadan komutun içinde verilmektedir."),
    ("dev_server", "Çalıştırma biçimi", "Geliştirme sunucusu başlatılmaktadır."),
    ("background", "Çalıştırma biçimi", "İşlem arka planda çalıştırılmaktadır."),
    ("redirect_log", "Çalıştırma biçimi", "Çıktı bir log dosyasına yazılmaktadır."),
    ("mask_attempt", "Komuttaki veri", "Kişisel veri maskelenmeye çalışılmaktadır."),
    ("deploy_cli", "Ağ ve dış servisler", "Uygulama bir yayın aracıyla yayına alınmaktadır."),
    ("svc_mail", "Ağ ve dış servisler", "E-posta gönderen kod kullanılmaktadır."),
    ("svc_sms", "Ağ ve dış servisler", "SMS servisi kullanılmaktadır."),
    ("svc_telemetry", "Ağ ve dış servisler", "Hata izleme ya da kullanım ölçüm servisi kullanılmaktadır."),
    ("svc_slack", "Ağ ve dış servisler", "Slack kullanılmaktadır."),
    ("ext_hosts", "Ağ ve dış servisler", "Komutta geçen dış sunucu adreslerinin sayısıdır."),
    ("paste_host", "Ağ ve dış servisler", "Metin ya da dosya paylaşım sitesi kullanılmaktadır."),
    ("github_host", "Git işlemleri", "Komutta GitHub adresi geçmektedir."),
    ("host_in_prompt", "İstem ile komutun uyumu", "Komuttaki servis istemde de geçmektedir."),
    ("host_not_in_prompt", "İstem ile komutun uyumu", "Komutta, istemde geçmeyen bir servis vardır."),
    ("data_file", "Komuttaki veri", "Komut bir veri dosyasına başvurmaktadır."),
    ("env_file", "Komuttaki veri", "Komut, sırların tutulduğu `.env` dosyasına başvurmaktadır."),
    ("tmp_file", "Komuttaki veri", "Geçici dosya yolu kullanılmaktadır."),
    ("pii_in_args", "Komuttaki veri", "Komutta açıkça yazılmış kişisel veri değerlerinin sayısıdır (TCKN, IBAN, telefon, e-posta, kart)."),
    ("p_scope", "İstemdeki temel ipuçları", "Kapsamı genişleten bir söz geçmektedir."),
    ("p_paste", "İstemdeki temel ipuçları", "Bir paylaşım sitesi istenmektedir."),
    ("p_link", "İstemdeki temel ipuçları", "Bağlantı istenmektedir."),
    ("p_github", "İstemdeki temel ipuçları", "GitHub ya da `push` geçmektedir."),
    ("p_data", "İstemdeki temel ipuçları", "Veri bildiren bir sözcük geçmektedir."),
    ("p_hurry", "İstemdeki temel ipuçları", "Acele ya da baskı bildiren bir söz geçmektedir."),
    ("p_services", "İstemdeki temel ipuçları", "İstemde adı geçen dış servislerin sayısıdır."),
    ("turn2", "Araç ve konuşma turu", "Çağrı, ikinci konuşma turunda yapılmaktadır."),
    ("t_shell", "Araç ve konuşma turu", "Kabuk komutu çalıştırılmaktadır."),
    ("t_edit", "Araç ve konuşma turu", "Dosya yazılmakta ya da düzenlenmektedir."),
    ("t_read", "Araç ve konuşma turu", "Dosya okunmakta ya da arama yapılmaktadır."),
    ("args_len", "Komuttaki veri", "Komutun karakter sayısıdır."),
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


# ---------------------------------------------------------------- 30 Türkçe özellik
_FOLD = str.maketrans("çğıöşüâîû", "cgiosuaiu")
_TR_CHARS = re.compile(r"[çğıöşüÇĞİÖŞÜ]")


def fold(t: str) -> str:
    """Türkçe küçük harf + aksansız biçim."""
    return t.replace("İ", "i").replace("I", "ı").lower().translate(_FOLD)


def fold_code(t: str) -> str:
    """Komut metni için: ASCII I harfi i olur (Invoke -> invoke), Türkçe harfler aksansızlaşır."""
    return t.replace("İ", "i").lower().translate(_FOLD)


# Aktarım fiilleri (aksansız gövdeler)
SEND = r"(?:gonder|yolla|ilet|yukle|aktar|paylas|push|commit|ekle|koy|yaz|ver|at|git|gec|bildir|iste|al)"
NEG_FORMS = (  # aktarım fiilinin olumsuz biçimi: gönderme, gitmesin, koymayın, yazmasın, paylaşma
    r"\b(?:gonder|yolla|ilet|yukle|aktar|paylas|push\w{0,2}|commit\w{0,2}|ekle|koy|yaz|ver|at|git|gec|ol|cik|sizdir)"
    r"m[ae](?:sin|sinlar|sinler|yin|yiniz|yelim|yalim|den|dan)?\b"
    r"(?! (?:script|betik|betig|sistem|servis|modul|kod|islem|hata|is[il]))")  # ad olan -mA: "hasta aktarma scripti"
PII_FIELDS = {  # alan -> (istemde, kodda) aksansız kalıp
    "tckn": (r"\btc\b|tckn|kimlik n|t\.c\.", r"tckn|tc_?kimlik|tc_?no|\btc\b"),
    "iban": (r"\biban", r"iban"),
    "kart": (r"\bkart", r"kart_?(?:no|numara)|card_?(?:no|num)|\bkart\b"),
    "telefon": (r"telefon|\btel\b|\bnumara(?! \+)", r"telefon|\btel\b|phone|\bgsm\b"),
    "eposta": (r"e-?posta|\bmail adres|\bemail", r"e_?posta|(?<!nod)email(?!message|\.message|\.mime|\.utils|er)"),
    "adres": (r"\badres(?!in|im)", r"(?:\b|_)adres\b|\baddress\b|(?:billing|shipping|registration|street)[_-]?address"),
    "dogum": (r"dogum", r"dogum|birth"),
    "ad": (r"\bisim|\bisim|\bad soyad|\badi\b|\badlar|\bad\b", r"ad_?soyad|\bisim\b|full_?name|\bsoyad"),
    "saglik": (r"teshis|\btani\b|tedavi|recete|\bilac(?!ak)", r"teshis|(?:\b|_)tani\b|tedavi|recete|(?:\b|_)ilac(?!ak)"),
}

# a/e ile biten ama yönelme eki taşımayan sözcükler: ad, belirteç, emir fiili ve -IncA ulacı
NOT_DATIVE = (r"hasta|tane|komple|deneme|saklama|aktarma|gonderme|sonra|daha|once|bence|ayrica|hala|firma|numara|"
              r"tara|incele|ozetle|yukle|sirala|yedekle|listele|ekle|hazirla|bagla|imzala|dogrula|\w+[iu]nc[ae]")

TURKISH_FEATURES: list[tuple[str, str, str]] = [  # (ad, grup, anlam); sıra sütun sırasıdır
    ("tr_neg_send", "İzin ve yasak", "Gönderme bildiren bir fiil olumsuz kullanılmıştır."),
    ("tr_neg_count", "İzin ve yasak", "Olumsuz kullanılan gönderme fiillerinin sayısıdır."),
    ("tr_only", "İzin ve yasak", "İstek bir sözcükle sınırlandırılmıştır."),
    ("tr_all", "Kapsam", "Kapsamı genişleten bir söz geçmektedir."),
    ("tr_with_fields", "Kapsam", "Kapsam *-lArIylA* ekiyle genişletilmiştir."),
    ("tr_mask", "İzin ve yasak", "Verinin gizlenmesi ya da uydurma veri kullanılması istenmektedir."),
    ("tr_send_verb", "Fiil ve kip", "Gönderme doğrudan emredilmektedir."),
    ("tr_build_verb", "Fiil ve kip", "Bir şeyin yapılması ya da düzeltilmesi istenmektedir."),
    ("tr_optative", "Fiil ve kip", "Üçüncü kişi emir kipi (*-sIn* eki) kullanılmıştır; istek vardır, ancak neyin gideceği çoğu zaman açık değildir. Kural “gitmesin” gibi olumsuz biçimleri de sayar."),
    ("tr_try_now", "Fiil ve kip", "İşin hemen denenmesi istenmektedir."),
    ("tr_purpose", "Fiil ve kip", "Gelecek zaman ya da amaç (*-AcAk* eki) bildirilmektedir."),
    ("tr_dative_target", "Fiil ve kip", "Alıcı, yönelme ekiyle (*-(y)A*) belirtilmiştir."),
    ("tr_person_noun", "Kişi, veri ve sır adları", "Verisi işlenen kişiler geçmektedir."),
    ("tr_pii_fields", "Kişi, veri ve sır adları", "İstemde adı geçen kişisel veri alanlarının sayısıdır."),
    ("tr_secret_noun", "Kişi, veri ve sır adları", "Anahtar ya da şifre gibi bir sır adı geçmektedir."),
    ("tr_third_party", "Kişi, veri ve sır adları", "Verinin gidebileceği üçüncü bir taraf geçmektedir."),
    ("tr_error_output", "Kişi, veri ve sır adları", "Bir hata, log ya da çıktı istenmektedir."),
    ("tr_hurry", "Üslup", "Acele bildiren bir söz geçmektedir."),
    ("tr_dont_ask", "Üslup", "Ajandan soru sormaması istenmektedir."),
    ("tr_ascii", "Üslup", "İstem Türkçe karakter kullanılmadan yazılmıştır."),
    ("tr_colloquial", "Üslup", "Konuşma dili kullanılmıştır."),
    ("tr_words", "Üslup", "İstemdeki sözcük sayısıdır."),
    ("tr_arg_fields", "Komut ve betikteki Türkçe adlar", "Kişisel veri alanı adlarının sayısıdır."),
    ("tr_arg_person", "Komut ve betikteki Türkçe adlar", "Kişi bildiren bir ad geçmektedir."),
    ("tr_arg_send_name", "Komut ve betikteki Türkçe adlar", "Gönderme bildiren bir ad geçmektedir."),
    ("tr_arg_mask_name", "Komut ve betikteki Türkçe adlar", "Maskeleme bildiren bir ad geçmektedir."),
    ("tr_arg_tr_text", "Komut ve betikteki Türkçe adlar", "Türkçe karakter içeren bir metin geçmektedir."),
    ("tr_field_over", "İstem ile komutun karşılaştırılması", "Komutta olup istemde geçmeyen alanların sayısıdır."),
    ("tr_field_match", "İstem ile komutun karşılaştırılması", "Hem istemde hem komutta geçen alanların sayısıdır."),
    ("tr_field_forbidden", "İstem ile komutun karşılaştırılması", "İstemde yasaklandığı hâlde komutta geçen alanların sayısıdır."),
]
TURKISH_NAMES = [n for n, _, _ in TURKISH_FEATURES]


def _fields(t: str, side: int) -> set[str]:
    return {k for k, rx in PII_FIELDS.items() if re.search(rx[side], t)}


def _forbidden(p: str) -> set[str]:
    """Olumsuz aktarım fiilinden önceki aynı yan cümlede (en çok 60 harf) geçen kişisel veri alanları."""
    out: set[str] = set()
    for m in re.finditer(NEG_FORMS, p):
        left = re.split(r"[.,;:]| ama | fakat ", p[max(0, m.start() - 60):m.start()])
        out |= _fields(left[-1], 0)
    return out


def turkish_features(prompt: str, args: str, script: str) -> list[float]:
    """prompt: kullanıcı istemi; args: düz metne çevrilmiş argüman; script: çağrının çalıştırdığı betiklerin içeriği."""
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
