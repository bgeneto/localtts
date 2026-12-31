import time
import unittest
import numpy as np
from app.backends import Backend
from app.config import Config
from app.pt import spell_out

MONEY = [
    ("R$ 25,90", "25 reais e 90 centavos"), ("R$\u00a025,90", "25 reais e 90 centavos"),
    ("R$ 1,00", "1 real"), ("R$ 1,50", "1 real e 50 centavos"), ("R$ 0,50", "50 centavos"),
    ("R$ 0,01", "1 centavo"), ("R$ 25,00", "25 reais"), ("R$25", "25 reais"),
    ("R$ 25,9", "25 reais e 90 centavos"), ("R$ 1.250,05", "1.250 reais e 5 centavos"),
    ("R$ 0,00", "0 reais"), ("R$ 5,899", "5,899 reais"),
    ("R$ 1.000.000,00", "1.000.000 de reais"), ("R$ 2,5 milhões", "2,5 milhões de reais"),
    ("R$ 1 milhão", "1 milhão de reais"), ("R$ 1 bilhão", "1 bilhão de reais"),
    ("R$ 2 bilhões", "2 bilhões de reais"), ("R$ 1 trilhão", "1 trilhão de reais"),
    ("R$ 2 trilhões", "2 trilhões de reais"), ("R$ 3 mil", "3 mil reais"), ("R$ 300 mil", "300 mil reais"),
    ("R$ 3 milhas", "3 reais milhas"),
    ("Custa R$ 25,90.", "Custa 25 reais e 90 centavos."), ("R$ 10, R$ 20", "10 reais, 20 reais"),
    ("R$ 10.", "10 reais."), ("R$ 10 reais", "10 reais"), ("R$ 1 real", "1 real"),
    ("R$ 2 milhões de reais", "2 milhões de reais"), ("R$ 10 realmente", "10 reais realmente"),
]
TIMES = [
    ("15h30", "quinze horas e 30 minutos"), ("2h", "duas horas"), ("1h05", "uma hora e 5 minutos"),
    ("9h00", "nove horas"), ("15h30min", "quinze horas e 30 minutos"), ("15:30h", "quinze horas e 30 minutos"),
    ("das 8h às 18h", "das oito horas às dezoito horas"), ("0h", "zero hora"), ("1h", "uma hora"),
    ("0h01", "zero hora e 1 minuto"), ("21h", "vinte e uma horas"), ("22h", "vinte e duas horas"),
    ("48h", "quarenta e oito horas"), ("15h30 min", "quinze horas e 30 minutos"),
    ("15h 21m", "quinze horas e 21 minutos"), ("15h21m", "quinze horas e 21 minutos"),
    ("16 h", "dezesseis horas"), ("2h 5min", "duas horas e 5 minutos"), ("15h 30 pessoas", "quinze horas 30 pessoas"),
    ("2h 30m 10s", "duas horas, 30 minutos e 10 segundos"), ("15h 21m 01.36s", "quinze horas, 21 minutos e 1,36 segundos"),
    ("2m30s", "2 minutos e 30 segundos"), ("1min01s", "1 minuto e 1 segundo"),
    ("12km e 3m", "12 quilômetros e 3 metros"), ("125 m", "125 metros"), ("125m", "125 metros"),
    ("às 15h, 21m de altura", "às quinze horas, 21 metros de altura"),
    ("15h30 minutos", "quinze horas e 30 minutos"), ("15h30 minha", "quinze horas e 30 minutos minha"),
]
CURRENCIES = [
    ("US$ 10", "10 dólares"), ("U$ 10", "10 dólares"), ("US$ 1", "1 dólar"), ("US$ 1,50", "1 dólar e 50 centavos"),
    ("US$ 0,50", "50 centavos"), ("US$ 1.000.000", "1.000.000 de dólares"), ("US$ 2 milhões", "2 milhões de dólares"),
    ("US$ 3 mil", "3 mil dólares"), ("US$ 5,899", "5,899 dólares"), ("US$ 10 dólares", "10 dólares"),
    ("US$ 2 milhões de dólares", "2 milhões de dólares"), ("US$ 10 reais", "10 dólares reais"),
    ("€ 10", "10 euros"), ("€1", "1 euro"), ("€ 10 euros", "10 euros"), ("10 €", "10 euros"),
    ("10,50€", "10 euros e 50 centavos"), ("1.000.000 €", "1.000.000 de euros"), ("1 €.", "1 euro."),
    ("10 €, 20 €", "10 euros, 20 euros"),
    ("£ 10", "10 libras"), ("£ 2", "duas libras"), ("£ 1", "uma libra"), ("£ 1,50", "uma libra e 50 centavos"),
    ("£ 2 mil", "duas mil libras"), ("£ 1.250,05", "mil duzentas e cinquenta libras e 5 centavos"),
    ("£ 2,5 milhões", "2,5 milhões de libras"),
]
UNITS = [
    *((f"2 {unit}", f"2 {name}") for unit, name in [
        ("km/h","quilômetros por hora"), ("m/s","metros por segundo"), ("km/l","quilômetros por litro"),
        ("km/L","quilômetros por litro"), ("km²","quilômetros quadrados"), ("km2","quilômetros quadrados"),
        ("m²","metros quadrados"), ("m2","metros quadrados"), ("m³","metros cúbicos"), ("m3","metros cúbicos"),
        ("km","quilômetros"), ("m","metros"), ("cm","centímetros"), ("mm","milímetros"), ("kg","quilos"),
        ("g","gramas"), ("mg","miligramas"), ("l","litros"), ("L","litros"), ("ml","mililitros"),
        ("mL","mililitros"), ("ha","hectares"), ("°C","graus Celsius"), ("ºC","graus Celsius"),
        ("°F","graus Fahrenheit"), ("ºF","graus Fahrenheit"), ("KB","kilobytes"), ("MB","megabytes"),
        ("GB","gigabytes"), ("TB","terabytes"), ("Mbps","megabits por segundo"), ("W","watts"),
        ("kW","quilowatts"), ("MW","megawatts"), ("kWh","quilowatts-hora"), ("V","volts"), ("Hz","hertz"),
        ("kHz","quilohertz"), ("MHz","megahertz"), ("GHz","gigahertz"), ("dB","decibéis"), ("min","minutos"),
        ("s","segundos")]),
    ("2 t", "duas toneladas"), ("2 kcal", "duas quilocalorias"), ("1 t", "uma tonelada"),
    ("1 km", "1 quilômetro"), ("1,75 m", "1,75 metro"), ("0,5 kg", "0,5 quilo"), ("1 dB", "1 decibel"),
    ("1 Hz", "1 hertz"), ("1 kWh", "1 quilowatt-hora"), ("1.250 km", "1.250 quilômetros"), ("5ha", "5 hectares"),
    ("80 km/h", "80 quilômetros por hora"), ("3 mil km", "3 mil quilômetros"), ("1 mil km", "1 mil quilômetros"),
    ("10\u00a0km", "10 quilômetros"), ("80-100 km/h", "80-100 quilômetros por hora"),
    ("80 a 100 km/h", "80 a 100 quilômetros por hora"), ("-5 °C", "-5 graus Celsius"), ("5 min.", "5 minutos."),
    ("km 45", "quilômetro 45"), ("no km 45,", "no quilômetro 45,"), ("n° 5", "número 5"), ("N° 5", "número 5"),
]
FEMININES = [
    ("2 listas", "duas listas"), ("2 revistas", "duas revistas"), ("2 paixões", "duas paixões"), ("2 torres", "duas torres"),
    ("2 alunas", "duas alunas"), ("22 pessoas", "vinte e duas pessoas"), ("200 pessoas", "duzentas pessoas"),
    ("1.200 pessoas", "mil e duzentas pessoas"), ("1.232 vagas", "mil duzentas e trinta e duas vagas"),
    ("2 mil pessoas", "duas mil pessoas"), ("200 mil pessoas", "duzentas mil pessoas"),
    ("501 casas", "quinhentas e uma casas"), ("2.000 pessoas", "duas mil pessoas"),
    ("1.002 vagas", "mil e duas vagas"), ("999.999 vezes",
     "novecentas e noventa e nove mil novecentas e noventa e nove vezes"),
    ("2 ou 3 vezes", "duas ou 3 vezes"), ("1 a 2 semanas", "uma a duas semanas"), ("2-3 vezes", "duas-3 vezes"),
    ("1 ou 2 vezes", "uma ou duas vezes"), ("2 a 3 mil pessoas", "duas a 3 mil pessoas"),
    ("2 novas alunas", "duas novas alunas"), ("2 segundas-feiras", "duas segundas-feiras"),
    ("2 VEZES", "duas VEZES"), ("2 mulheres", "duas mulheres"), ("2 razões", "duas razões"),
    ("2 algemas", "duas algemas"), ("2 gemas", "duas gemas"), ("2 somas", "duas somas"),
    ("1 vez", "uma vez"), ("1 hora", "uma hora"), ("1 pessoa", "uma pessoa"), ("21 alunas", "vinte e uma alunas"),
]
ABBREVIATIONS = [
    *((f"{short}. Lima", f"{full} Lima") for short, full in [
        ("Av","Avenida"), ("Pça","Praça"), ("Rod","Rodovia"), ("Sr","Senhor"), ("Sra","Senhora"),
        ("Srta","Senhorita"), ("Dr","Doutor"), ("Dra","Doutora"), ("Prof","Professor"),
        ("Profa","Professora"), ("Sto","Santo"), ("Sta","Santa"), ("Srs","Senhores"), ("Sras","Senhoras"),
        ("Drs","Doutores"), ("pág","página"), ("págs","páginas"), ("tel","telefone"), ("art","artigo"),
        ("arts","artigos"), ("séc","século"), ("cap","capítulo"), ("vol","volume"), ("fig","figura"),
        ("obs","observação"), ("ex","exemplo"), ("Al","Alameda"), ("Trav","Travessa"), ("Eng","Engenheiro"),
        ("Cia","Companhia"), ("Gov","Governador"), ("Exmo","Excelentíssimo"), ("Exma","Excelentíssima"),
        ("p. ex","por exemplo"), ("P. ex","Por exemplo"), ("PÁG","Página"), ("Art","Artigo")]),
    ("ligue 3107-1234.", "ligue três um zero sete, um dois três quatro."),
    ("(61) 99999-1234", "(61) nove nove nove nove nove, um dois três quatro"),
    ("CEP 70910-900", "CEP sete zero nove um zero, nove zero zero"), ("de 1998-2002", "de 1998 a 2002"),
    ("2000-5000 pessoas", "2000 a 5000 pessoas"), ("4004-3000", "quatro zero zero quatro, três zero zero zero"),
    ("p.ex. um", "por exemplo um"), ("Tel.: 3107", "Telefone: 3107"), ("obs.: a", "observação: a"),
    ("Ex.: um", "Exemplo: um"), ("o art. (novo)", "o artigo (novo)"), ("séc. XXI", "século XXI"),
    ("22 págs. lidas", "vinte e duas páginas lidas"),
    ("Silva Ltda.", "Silva Limitada."), ("Silva Ltda. Depois", "Silva Limitada. Depois"),
    ("Silva Ltda. e Cia", "Silva Limitada e Cia"), ("João Jr.\n", "João Júnior.\n"),
    ("João Jr. Ótimo", "João Júnior. Ótimo"), ("João Jr., sim", "João Júnior, sim"),
    ("na R. Augusta", "na Rua Augusta"), ("Da R. Augusta", "Da Rua Augusta"), ("à R. Augusta", "à Rua Augusta"),
    ("pela R. Augusta", "pela Rua Augusta"),
    ("na av. Brasil", "na avenida Brasil"), ("o dr. Silva", "o doutor Silva"),
    ("Av. 9 de Julho", "Avenida 9 de Julho"), ("AV. BRASIL", "Avenida BRASIL"), ("Prof. Dr. Silva", "Professor Doutor Silva"),
]
UNCHANGED = [
    "CIA. dos EUA", "2 seguranças", "2 lixões", "2 jornalistas", "600 km ²",
    "", " \n\t ", "Olá,  mundo!\r\n", "1.250", "3,5%", "nº 1º 15:30", "$ 10", "R$", "R$ e pronto",
    "BR$ 10", "R$ 1.25", "R$ 10k", "15:30", "2,5h", "João 3:16", "3h75", "100h", "H2O",
    "etc. e tal", "R. Augusta", "Fale com o Sr.", "Dr.Silva", "XDr. Silva",
    "2024-05-10", "ISBN 978-85-359-0277-5", "Boeing 737-800", "COVID-19",
    "5G", "4K", "3D", "2x", "1°", "25°", "A4 m", "5 hab/km²", "10 m-l", "10 km/s", "5 m'",
    "1.25 km", "1/2 kg", "em km2",
    "S.A.", "S.A. Lima", "et al. mostram", "et al. (2020)", "gov.br", "J. R. Silva", "R. Augusta", "na R. e",
    "Pág.", "22 págs.",
    "-5", "século XXI", "5º", "10%",
    "10 pessoas", "12 aulas", "100 casas", "2 alunos", "200 dias", "2 milhões de pessoas", "2,5 horas",
    "capítulo 1 mostra", "1 mil pessoas", "1.000 pessoas", "1.000.000 pessoas", "1234567 pessoas",
    "2024 vagas", "1900 mulheres", "2 dias", "1 a 2 dias", "200 gramas", "2 mapas", "2 artistas",
    "2 problemas", "2 idiomas", "2 corações", "2 personagens", "2 delas", "2 guarda-chuvas", "2 clientes",
    "2vezes", "2º vezes", "-2 vezes", "COVID-2 mortes", "3:2 vezes",
]
CASES = MONEY + CURRENCIES + TIMES + UNITS + FEMININES + ABBREVIATIONS + [(t, t) for t in UNCHANGED]

class SpellOut(unittest.TestCase):
    def test_examples(self):
        for text, expected in CASES:
            with self.subTest(text=text): self.assertEqual(spell_out(text), expected)

    def test_idempotent(self):
        for text, _ in CASES:
            with self.subTest(text=text): self.assertEqual(spell_out(spell_out(text)), spell_out(text))

    def test_linear_time(self):
        texts = [(unit*16384)[:16384] for unit in ["1.111", ".111", "R$ ", "9h", "9h9h9h ", "Sr. ", "1", " ", "1:11",
                                                   "2 ", "1 a ", "2-", "1.111 ", "5 k", "pág. ", "1 € ", "Jr. ", "na "]]
        texts += [prefix + (unit*16384)[:16384-len(prefix)] for prefix, unit in
                  [("R$ 1", ".111"), ("R$ ", "1"), ("R$ 1,", "1"), ("R$", " "), ("R$ 1", " "), ("Sr.", " "),
                   ("1", " "), ("1 a 1", " "), ("Jr.", " "), ("na", " "), ("2 ", "a-"), ("p.", " ")]]
        start = time.perf_counter()
        for text in texts:
            spell_out(text)
        self.assertLess(time.perf_counter() - start, 1)

class Fake:
    def __init__(self):
        self.calls = []

    def generate(self, text, *, language, voice):
        self.calls.append(text)
        return np.zeros(1, np.float32)

    def generate_stream(self, text, *, language, voice):
        self.calls.append(text)
        yield np.zeros(1, np.float32)

    def infer_stream(self, text, *, language, speaker, sentences=False):
        self.calls.append(text)
        yield np.zeros(1, np.float32)

class Equations(unittest.TestCase):
    def test_spoken(self):
        for text, expected in [
            ("x = 10,1 m + (4,2 m/s²) · t²",
             "x = 10,1 metros + (4,2 metros por segundo ao quadrado) vezes tê ao quadrado"),
            ("1 m/s²", "1 metro por segundo ao quadrado"), ("em m/s².", "em metros por segundo ao quadrado."),
            ("em m³", "em metros cúbicos"), ("média, em m/s, e", "média, em metros por segundo, e"),
            ("(km/h)", "(quilômetros por hora)"), ("por m³", "por metro cúbico"), ("5 m³", "5 metros cúbicos"),
            ("a vazão, em m³/s, foi 4.200 m³/s", "a vazão, em metros cúbicos por segundo, foi 4.200 metros cúbicos por segundo"),
            ("1.000 kg/m³", "1.000 quilos por metro cúbico"), ("3·Δx", "3 vezes Δx"), ("½·g·t²/2", "½ vezes g vezes tê ao quadrado/2"),
            ("v² = v₀² + 2·a·d", "vê ao quadrado = v₀ ao quadrado + duas vezes a vezes d"), ("E = mc²", "E = mc ao quadrado"),
            ("x²y³", "xis ao quadrado ípsilon ao cubo"), ("5t²", "5 tê ao quadrado"), ("(a + b)²", "(a + b) ao quadrado"),
            ("10⁻³ m", "10 elevado a menos três m"), ("x⁴ + xⁿ", "xis elevado a quatro + xis elevado a ene"),
            ("10²²", "10 elevado a vinte e dois"), ("a − b", "a menos b"), ("−2", "menos 2"), ("= −2", "= menos 2")]:
            with self.subTest(text=text):
                self.assertEqual(spell_out(text), expected)
                self.assertEqual(spell_out(expected), expected)

    def test_left_alone(self):
        for text in ["5 hab/km²", "R$/m²", "m³/dia", "Silva²", "nota x¹", "t₁ e t₂", "Brasil · Chile", "2026 · 5 fotos", "a - b"]:
            with self.subTest(text=text):
                self.assertEqual(spell_out(text), text)

    def test_long_input(self):
        start = time.perf_counter()
        for text in ["²" * 100000, "x²" * 50000, "a·" * 50000, " " * 100000 + "·", "−" * 100000, "x₁" * 50000, "x" + "₁" * 100000]:
            spell_out(text)
        self.assertLess(time.perf_counter() - start, 5)

class Ligatures(unittest.TestCase):
    def test_from_pdf(self):
        self.assertEqual(spell_out("material \ufb02utuante \ufb01cou, o\ufb03ce"), "material flutuante ficou, office")

class Acronyms(unittest.TestCase):
    def test_in_parentheses(self):
        for text, expected in [
            ("a Casa de Força 1 (CF1) em dezembro", "a Casa de Força 1, cê éfe1, em dezembro"),
            ("da margem direita \n(LBMD)?", "da margem direita, éle bê ême dê?"),
            ("o instituto (IBGE), que", "o instituto, i bê gê é, que"), ("a ordem (OAB).", "a ordem, ó á bê."),
            ("a agência (ANEEL) e a (ONU).", "a agência, ANEEL, e a, ONU."), ("a cúpula (COP30) foi", "a cúpula, COP30, foi"),
            ("voo A: (P1) sobre o vão; (P2) a montante", "voo A: pê1, sobre o vão; pê2, a montante"),
            ("o item (APTO) e (EXTRA).", "o item, APTO, e, EXTRA."),
            ("(CF1) é a casa", "cê éfe1, é a casa"), ("Fim.\n\n(CF1) abriu", "Fim.\n\ncê éfe1, abriu"),
            ("Fim. (CF1) abriu", "Fim. cê éfe1, abriu"), ("A casa (CF1)\n\nTexto", "A casa, cê éfe1\n\nTexto")]:
            with self.subTest(text=text):
                self.assertEqual(spell_out(text), expected)
                self.assertEqual(spell_out(expected), expected)

    def test_without_vowels(self):
        for text, expected in [
            ("com a CF1 recebendo", "com a cê éfe1 recebendo"), ("entre VTP e CF1;", "entre vê tê pê e cê éfe1;"),
            ("do LBMD.", "do éle bê ême dê."), ("as casas (CF1 e CF2) e", "as casas (cê éfe1 e cê éfe2) e"),
            ("O CNPJ e o PSDB", "O cê êne pê jota e o pê ésse dê bê"), ("500 GB em MP3", "500 gigabytes em ême pê3"),
            ("MP3 s", "ême pê3 s"), ("CPF 123.456.789-00", "cê pê éfe 123.456.789-00"), ("10 KM", "10 cá ême")]:
            with self.subTest(text=text):
                self.assertEqual(spell_out(text), expected)
                self.assertEqual(spell_out(expected), expected)

    def test_left_alone(self):
        for text in ["século XX e", "KKKK que", "a ONU e o IBGE", "em km, kg e", "Sr Silva", "HK$ 10", "TCE-DF", "a UnB (UnB) e", "o tomo (IV) e", "a casa (azul) e", "a doença (COVID-19) e",
                     "f(X) e", "o ano (2025) e"]:
            with self.subTest(text=text):
                self.assertEqual(spell_out(text), text)

    def test_long_input(self):
        start = time.perf_counter()
        for text in ["(" * 100000, "(" + "A" * 100000, "(" + "A" * 100000 + ")", " " * 100000, " \n" * 100000, "B" * 100000, "a (CF1) e " * 100000]:
            spell_out(text)
        self.assertLess(time.perf_counter() - start, 5)

class Routing(unittest.TestCase):
    TEXT = "O Dr. Silva paga R$ 25,90 às 15h30."
    SPOKEN = "O Doutor Silva paga 25 reais e 90 centavos às quinze horas e 30 minutos."

    def test_backends(self):
        for backend, lang, voice, expected in [
            ("kitten", "pt", "Juliana", self.SPOKEN), ("kitten", "en", "Eleanor", self.TEXT),
            ("neutts", "pt", "sofia", self.TEXT)]:
            engine = Backend(Config(backend,"sk-"+"a"*40,"pt",("pt","en"),2,4096,32768,600,"int4"))
            for method in ["infer", "stream"]:
                with self.subTest(backend=backend, lang=lang, method=method):
                    engine.model = Fake()
                    list(getattr(engine, method)(self.TEXT, lang, voice))
                    self.assertEqual(engine.model.calls, [expected])

if __name__=="__main__": unittest.main()
