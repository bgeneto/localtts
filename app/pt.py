"""Spell out the written Portuguese that espeak-ng misreads, for Kitten."""
import re

# [0-9], not \d, and no unbounded int(): Python rejects very long digit strings.
WHOLE = r"[0-9]{1,3}(?:\.[0-9]{3})+|[0-9]+"
# The lookahead leaves "R$ 1.25" or "R$ 10k" alone instead of rewriting half a number.
AMOUNT = (rf"({WHOLE})(?:,([0-9]+))?(?!\w|[.,][0-9])"
          r"(\s+(?i:mil|milhão|milhões|bilhão|bilhões|trilhão|trilhões)(?!\w))?")

def _currency(pattern, one, many):
    repeated = rf"(?:\s+(?:de\s+)?(?:{one}|{many})(?!\w))?"  # "R$ 10 reais" must not say "reais" twice.
    return re.compile(pattern + repeated), one, many

MONEY = [_currency(rf"(?<!\w){symbol}\s*{AMOUNT}", one, many) for symbol, one, many in [
    (r"R\$", "real", "reais"), (r"US?\$", "dólar", "dólares"), ("€", "euro", "euros"), ("£", "libra", "libras")]]
# "10,50€" (the empty group is the missing scale word). Before a number, "€" belongs to that number.
MONEY.append(_currency(rf"(?<![\w.,])({WHOLE})(?:,([0-9]+))?\s*€(?!\w|\s*[0-9])()", "euro", "euros"))

# Phone numbers ("3107-1234", "99999-1234") and postcodes ("70910-900"): espeak reads the hyphen as "menos".
CODE = re.compile(r"(?<![\w.,/$-])(?<!\$\s)(?:([0-9]{4,5})-([0-9]{4})|([0-9]{5})-([0-9]{3}))(?![\w/-]|[.,][0-9])")
DIGITS = "zero um dois três quatro cinco seis sete oito nove".split()

# "m" is minutes only right after an hour ("15h 21m") or before seconds ("2m30s"); alone it is metres.
# The lookbehind keeps "2,5h" and the minutes of "15:30h" from being read as hours of their own.
SECONDS = r"([0-5]?[0-9](?:[.,][0-9]+)?)\s?s(?:eg(?:undos?)?)?"
TIME = re.compile(r"(?<![\w.,:])([0-9]{1,2})(?::([0-5][0-9])\s?h|\s?h(?:([0-5][0-9])(?:\s?min(?:utos?)?)?"
                  rf"|\s?([0-5]?[0-9])\s?m(?:in(?:utos?)?)?(?:\s?{SECONDS})?)?)(?!\w)")
MINUTES = re.compile(r"(?<![\w.,:])([0-9]{1,2})m(?:in)?([0-5][0-9])s(?!\w)")

# "(s)" marks what takes the plural; "|" separates an irregular pair.
MEASURES = {
    "km/h":"quilômetro(s) por hora", "m/s":"metro(s) por segundo", "m/s²":"metro(s) por segundo ao quadrado",
    "km/l":"quilômetro(s) por litro", "km/L":"quilômetro(s) por litro",
    "km²":"quilômetro(s) quadrado(s)", "km2":"quilômetro(s) quadrado(s)",
    "m²":"metro(s) quadrado(s)", "m2":"metro(s) quadrado(s)", "m³":"metro(s) cúbico(s)", "m3":"metro(s) cúbico(s)",
    "cm²":"centímetro(s) quadrado(s)", "mm²":"milímetro(s) quadrado(s)", "cm³":"centímetro(s) cúbico(s)",
    "m³/s":"metro(s) cúbico(s) por segundo", "m3/s":"metro(s) cúbico(s) por segundo",
    "m³/h":"metro(s) cúbico(s) por hora", "kg/m³":"quilo(s) por metro cúbico", "g/cm³":"grama(s) por centímetro cúbico",
    "km":"quilômetro(s)", "m":"metro(s)", "cm":"centímetro(s)", "mm":"milímetro(s)",
    "kg":"quilo(s)", "g":"grama(s)", "mg":"miligrama(s)", "t":"tonelada(s)",
    "l":"litro(s)", "L":"litro(s)", "ml":"mililitro(s)", "mL":"mililitro(s)", "ha":"hectare(s)",
    "°C":"grau(s) Celsius", "ºC":"grau(s) Celsius", "°F":"grau(s) Fahrenheit", "ºF":"grau(s) Fahrenheit",
    "KB":"kilobyte(s)", "MB":"megabyte(s)", "GB":"gigabyte(s)", "TB":"terabyte(s)", "Mbps":"megabit(s) por segundo",
    "W":"watt(s)", "kW":"quilowatt(s)", "MW":"megawatt(s)", "kWh":"quilowatt(s)-hora", "V":"volt(s)",
    "Hz":"hertz", "kHz":"quilohertz", "MHz":"megahertz", "GHz":"gigahertz",
    "kcal":"quilocaloria(s)", "dB":"decibel|decibéis", "min":"minuto(s)", "s":"segundo(s)",
}
# Longest first. The lookahead leaves "km/s", "m-l" and other compounds that are not in the table.
MEASURE = re.compile(rf"(?<![\w.,/:])(({WHOLE})(?:,[0-9]+)?(\s*mil(?!\w))?)\s*"
                     rf"({'|'.join(sorted(MEASURES, key=len, reverse=True))})(?![\w°']|\s?[/²³]|-[^\W\d_])")
# A road marker ("km 45"); the space keeps a bare "km2" from matching.
MARKER = re.compile(r"(?<![\w/])(?<![0-9]\s)km\s+(?=[0-9])")
NUMBER_SIGN = re.compile(r"(?<!\w)[nN]°\s*(?=[0-9])")  # Typed with a degree sign; "nº" is read correctly.

def _cases(table):
    return {k: v.lower() if k.islower() else v[0].upper() + v[1:]
            for s, v in table.items() for k in (s, s.lower(), s.upper(), s.capitalize())}

# Listed spellings, not re.I, which would also match letters that are not in the table.
# "Al" has that one spelling: "et al." is not an avenue.
SHORT = _cases({
    "Av":"Avenida", "Pça":"Praça", "Rod":"Rodovia", "Trav":"Travessa", "Sr":"Senhor", "Sra":"Senhora",
    "Srta":"Senhorita", "Srs":"Senhores", "Sras":"Senhoras", "Dr":"Doutor", "Dra":"Doutora", "Drs":"Doutores",
    "Prof":"Professor", "Profa":"Professora", "Eng":"Engenheiro", "Gov":"Governador", "Exmo":"Excelentíssimo",
    "Exma":"Excelentíssima", "Sto":"Santo", "Sta":"Santa", "Cia":"Companhia", "pág":"página", "págs":"páginas",
    "tel":"telefone", "art":"artigo", "arts":"artigos", "séc":"século", "cap":"capítulo", "vol":"volume",
    "fig":"figura", "obs":"observação", "ex":"exemplo", "p. ex":"por exemplo",
}) | {"Al":"Alameda"}
del SHORT["CIA"]  # The agency.
# Only before another word, number, "(" or ":": a final period still has to end the sentence.
ABBREVIATION = re.compile(r"(?<!\w)(" + "|".join(SHORT).replace(". ", r"\.\s*") + r")\.(?=:|\s*\(|\s+[^\W_])")
# These often do end a sentence, so they are expanded anywhere and the period is kept there.
CLOSING = _cases({"Ltda":"Limitada", "Jr":"Júnior"})
CLOSER = re.compile(rf"(?<!\w)({'|'.join(CLOSING)})\.(?!\w)")
FOLLOWING = re.compile(r"(\s*)(\S?)")
# "R." is also an initial, so it is a street only after these words.
STREET = re.compile(r"(?<!\w)((?i:na|da|à|pela)\s+)R\.(?=\s+[A-ZÀ-ÖØ-Þ])")

# Feminine, for "hora" and other feminine nouns: espeak says "dois horas" for digits.
ONES = ("zero uma duas três quatro cinco seis sete oito nove dez onze doze treze quatorze quinze "
        "dezesseis dezessete dezoito dezenove").split()
TENS = "vinte trinta quarenta cinquenta sessenta setenta oitenta noventa".split()
HUNDREDS = "cento duzentas trezentas quatrocentas quinhentas seiscentas setecentas oitocentas novecentas".split()
GENDERED = re.compile(r"\b(?:uma|duas|\w+entas)\b")  # Words that differ from the masculine.

# Guessing gender from a plural: a wrong "duas" is worse than a missed one, so the lists are short.
FEMININE_ENDINGS = ("as", "ções", "sões", "stões", "giões", "niões", "zões", "siões", "xões", "dades", "gens", "tudes", "ises")
FEMININE = set(
    "vezes mulheres partes fotos redes mãos mortes chances bases leis artes fontes hipóteses fases cores classes "
    "árvores vozes flores raízes aves ordens dores nuvens pontes paredes espécies sedes noites tardes mães chaves "
    "doses séries frases crises análises luzes nozes cruzes atrizes superfícies irmãs manhãs maçãs "
    "torres carnes teses sínteses próteses motos equipes lentes grades frentes enchentes fraudes manchetes vitrines "
    "matrizes diretrizes cicatrizes multidões campeãs filiais vans listas pistas revistas entrevistas conquistas".split())
MASCULINE = set(
    "dias mapas planetas atletas colegas poetas diplomatas astronautas cosmonautas internautas atlas fantasmas "
    "cinemas dramas climas gramas quilogramas israelitas croatas compatriotas suicidas autarcas democratas "
    "tecnocratas burocratas aristocratas cometas pijamas sofás paraquedas pára-quedas guarda-chuvas personagens "
    "calções corações lixões apenas mas elas delas nelas aquelas daquelas naquelas essas dessas nessas estas destas "
    "nestas duas atrás seguranças alertas recrutas cineastas entusiastas indígenas belgas camaradas cirurgiões".split())
# "1" needs a known noun: "capítulo 1 mostra" must not change.
SINGULAR = set(
    "pessoa hora semana vez aula aluna página parte noite tarde casa mulher criança empresa xícara colher fatia "
    "unidade dose caixa garrafa cidade escola sala mesa cadeira reunião questão pergunta resposta palavra letra "
    "linha foto música moeda libra tonelada caloria quilocaloria milha vaga nota prova mensagem ligação".split())
# 1 to 999.999. Only the number is replaced; the lookahead reads "mil", a second number and the noun.
# The lookbehind also covers "º" and "ª", which \w includes.
COUNTED = r"(?:[1-9][0-9]{0,2}\.[0-9]{3}|[0-9]{1,6})"
NOUN = re.compile(rf"(?<![\w.,/:$-])({COUNTED})(?=(\s+mil)?((?:\s+(?:a|ou)\s+|-){COUNTED}(?:\s+mil)?)?"
                  r"\s+([^\W\d_]+(?:-[^\W\d_]+)*))")

# "(CF1)": the model rushes and softens what is in parentheses, so an acronym there goes between commas, letter by letter.
# Only spaces and one line break are taken with it: a blank line is a new paragraph.
ACRONYM = re.compile(r"(?<![ \t])[ \t]*(?:\n[ \t]*)?\(([A-Z]{2,}(?=[0-9)])|[A-Z](?=[0-9]))([0-9]{0,3})\)")
CONTINUES = re.compile(r"[ \t]+[^\W_]")
# Without vowels it is spelled anywhere: "LBMD", "CF1". Not "XX" (a numeral), "KKK" (laughter) or "TCE-DF".
CONSONANTS = re.compile(r"(?<!\w)(?<!\w[-.@])(?![XV]+(?!\w))(?!([A-Z])\1+(?!\w))([B-DF-HJ-NP-TV-Z]{2,6})([0-9]{0,3})(?![\w$])")
LETTERS = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "á bê cê dê é éfe gê agá i jota cá éle ême êne ó pê quê érre ésse tê u vê "
                   "dáblio xis ípsilon zê".split()))
# Said as a word (ONU, ANEEL, FIESP), going by its syllables; SPELLED lists those that look like words but are not.
SYLLABLES = re.compile(r"(?:(?:[BCDFGPTV]R|[BCFGPT]L|[CLNP]H|QU|[BCDFGJLMNPRSTVXZ])?[AEIOU]+(?:[LMNRSXZ]|[CP](?=T))?)+"
                       r"(?:SP|RJ|BS|[BCDFGKLMNPRSTVXZ])?")
SPELLED = {"AGU", "API", "IA", "IPTU", "OAB", "TI", "TRE", "UTI"}

def _letters(letters, digits):
    # The digits stay attached: apart, a second pass would read "ême pê 3 s" as three seconds.
    return " ".join(LETTERS[c] for c in letters) + digits

def _acronym(m):
    letters, digits = m.groups()
    if not letters.strip("IVX") and not digits:  # A Roman numeral.
        return m[0]
    word = len(letters) > 5 or letters not in SPELLED and SYLLABLES.fullmatch(letters)
    previous = m.string[max(m.start() - 1, 0):m.start()]
    opening = ", " if previous.isalnum() or previous and previous in "%\"”»)" else m[0][:m[0].index("(")]
    return (opening + (letters + digits if word else _letters(letters, digits))
            + ("," if CONTINUES.match(m.string, m.end()) else ""))

# Equations: espeak reads "t²" as "tê dois", "·" as "ponto centrado", and skips "−" (the real minus sign, not a hyphen).
LETTER = "[A-Za-zΑ-Ωα-ω]"
# Units with a power or a slash are also read without a number: "em m/s", and "por m²" in the singular.
UNIT = re.compile(rf"(?<![\w/])((?i:por|cada|um|[dn]?o)\s+)?"
                  rf"({'|'.join(sorted((u for u in MEASURES if set(u) & set('²³/')), key=len, reverse=True))})(?![\w/])")
# The base is a number, a closing parenthesis, one variable ("t²", "v₀²", "2t²") or two ("mc²"), but not a unit ("km²").
POWER = re.compile(rf"(?:(?<!{LETTER})(?<!/)(?!m[²³]/{LETTER})(?:({LETTER})|(?![cdhkm]m)([a-z]{{2}})|({LETTER}[₀-₉]+))|(?<=[0-9)]))"
                   r"([⁰¹²³⁴-⁹⁻ⁿ]+)")
SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
# Only between numbers, single letters and parentheses, and not after a year: "·" also separates items ("2026 · 5 min").
TIMES = re.compile(rf"(?:(?<![0-9]{{4}})(?<=[0-9)½¼¾₀-₉²³⁴-⁹])|(?<!{LETTER}{LETTER})(?<={LETTER}))"
                   rf"[ \t]?[·⋅][ \t]?(?=[0-9(Α-Ωα-ω]|{LETTER}(?!{LETTER}))")
MINUS = re.compile(r"\s?−\s?(?=[\w(])")

def _unit(m):
    return (m[1] or "") + MEASURES[m[2]].replace("(s)", "" if m[1] else "s")

def _power(m):
    exponent = m[4].translate(SUPERSCRIPTS)
    if exponent == "1" or not re.fullmatch("-?[0-9]{1,2}|ⁿ", exponent):  # "¹" is a footnote.
        return m[0]
    if exponent in ("2", "3"):
        said = "ao quadrado" if exponent == "2" else "ao cubo"
    else:
        # In words: a second pass would take "3 m" for a measure.
        number = "ene" if exponent == "ⁿ" else re.sub("uma$", "um", re.sub("duas$", "dois", _words(abs(int(exponent)))))
        said = f"elevado a {'menos ' * (exponent[0] == '-')}{number}"
    base = LETTERS.get(m[1].upper(), m[1]) if m[1] else m[2] or m[3] or ""
    before, after = m.string[max(m.start() - 1, 0):m.start()], m.string[m.end():m.end() + 1]
    return " " * bool(base and before.isdecimal()) + f"{base} {said}" + " " * after.isalnum()

def _count(n, one, many):
    return f"{n} {one if n == 1 else many}"

def _money(m, one, many):
    whole, decimals, scale = m.groups()
    number = f"{whole},{decimals}" if decimals else whole
    if scale:
        return f"{number}{scale} {many if scale.strip().lower() == 'mil' else 'de ' + many}"
    if decimals and len(decimals) > 2:  # Fuel prices are not centavos.
        return f"{number} {many}"
    cents = int((decimals or "").ljust(2, "0"))
    digits = whole.replace(".", "").lstrip("0")
    parts = []
    if digits or not cents:
        unit = one if digits == "1" else f"de {many}" if digits.endswith("000000") else many
        parts.append(f"{whole} {unit}")
    if cents:
        parts.append(_count(cents, "centavo", "centavos"))
    return " e ".join(parts)

def _code(m):
    first, last = m[1] or m[3], m[2] or m[4]
    low, high = int(first), int(last)
    # Years ("1998-2002") and round numbers ("2000-5000 pessoas") are ranges.
    if low < high and (low >= 1900 and high <= 2099 or low % 100 == high % 100 == 0) and m[1]:
        return f"{first} a {last}"
    return ", ".join(" ".join(DIGITS[int(d)] for d in part) for part in (first, last))

def _words(n):
    """Feminine words for 0 to 999.999."""
    thousands, rest = divmod(n, 1000)
    if thousands:
        head = "mil" if thousands == 1 else f"{_words(thousands)} mil"
        if not rest:
            return head
        return head + (" e " if rest < 100 or rest % 100 == 0 else " ") + _words(rest)
    if n == 100:
        return "cem"
    parts = [HUNDREDS[n//100 - 1]] if n >= 100 else []
    n %= 100
    if n >= 20:
        parts.append(TENS[n//10 - 2])
        n %= 10
    if n or not parts:
        parts.append(ONES[n])
    return " e ".join(parts)

def _time(m):
    hour, minutes, seconds = int(m[1]), int(m[2] or m[3] or m[4] or 0), (m[5] or "").replace(".", ",")
    parts = [f"{_words(hour)} {'hora' if hour < 2 else 'horas'}"]
    if minutes:
        parts.append(_count(minutes, "minuto", "minutos"))
    if seconds.strip("0,"):
        seconds = re.sub("^0(?=[0-9])", "", seconds)
        parts.append(f"{seconds} {'segundo' if seconds == '1' else 'segundos'}")
    return " e ".join([", ".join(parts[:-1]), parts[-1]] if parts[1:] else parts)

def _minutes(m):
    return f"{_count(int(m[1]), 'minuto', 'minutos')} e {_count(int(m[2]), 'segundo', 'segundos')}"

def _measure(m):
    number, whole, mil, symbol = m.groups()
    singular = not mil and whole.replace(".", "").lstrip("0") in ("", "1")  # Below 2.
    name = MEASURES[symbol]
    if "|" in name:
        return f"{number} {name.split('|')[not singular]}"
    return f"{number} {name.replace('(s)', '' if singular else 's')}"

def _closing(m):
    space, char = FOLLOWING.match(m.string, m.end()).groups()
    return CLOSING[m[1]] + ("." if not char or space and char.isupper() else "")

def _feminine(word):
    if len(word) < 4 or word in MASCULINE:
        return False
    if word in FEMININE:
        return True
    if word.endswith(("istas", "emas", "omas", "gramas")) and word not in ("algemas", "gemas", "somas", "gomas"):
        return False
    return word.endswith(FEMININE_ENDINGS)

def _agree(m):
    digits, mil, pair, noun = m.groups()
    n, noun = int(digits.replace(".", "")), noun.lower()
    year = len(digits) == 4 and 1900 <= n <= 2099
    if year or mil and not 2 <= n <= 999:  # "1 mil" is not "uma mil".
        return digits
    feminine = noun in SINGULAR if n == 1 and not (mil or pair) else _feminine(noun)
    words = _words(n)
    return words if feminine and GENDERED.search(words) else digits

# Text copied from a PDF has "fl" and "fi" as one character, which espeak reads out as its character code.
LIGATURES = str.maketrans({"\ufb00":"ff", "\ufb01":"fi", "\ufb02":"fl", "\ufb03":"ffi", "\ufb04":"ffl"})

def spell_out(text):
    text = CODE.sub(_code, text.translate(LIGATURES))
    # Order matters: the numbers and nouns that earlier steps write still need to agree.
    for pattern, one, many in MONEY:
        text = pattern.sub(lambda m: _money(m, one, many), text)
    text = TIMES.sub(" vezes ", text)
    text = MEASURE.sub(_measure, MINUTES.sub(_minutes, TIME.sub(_time, text)))
    text = POWER.sub(_power, UNIT.sub(_unit, text))
    text = MINUS.sub(lambda m: " menos " if m.start() else "menos ", text)
    text = NUMBER_SIGN.sub("número ", MARKER.sub("quilômetro ", text))
    text = ABBREVIATION.sub(lambda m: SHORT[re.sub(r"\.\s*", ". ", m[1])], text)
    text = STREET.sub(r"\1Rua", CLOSER.sub(_closing, text))
    text = ACRONYM.sub(_acronym, NOUN.sub(_agree, text))
    return CONSONANTS.sub(lambda m: _letters(m[2], m[3]), text)
