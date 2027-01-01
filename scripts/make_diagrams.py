"""Οι σχηματικές εικόνες (SVG) της εργασίας. Μετατροπή σε PDF με Chromium: scripts/svg2pdf.js"""
from pathlib import Path

FIG = Path(__file__).resolve().parents[1] / "results" / "figures"
BLUE, ORANGE, AQUA, INK, GREY, LIGHT = "#257de0", "#f47230", "#00b894", "#191919", "#555555", "#eef3f9"


def text(x, y, s, size=17, color=INK, anchor="middle", bold=False):
    out = ""
    for k, line in enumerate(s.split("\n")):
        out += (f'<text x="{x}" y="{y + k * size * 1.28:.0f}" font-size="{size}" fill="{color}" '
                f'text-anchor="{anchor}"{" font-weight=\"bold\"" if bold else ""}>{line}</text>')
    return out


def rect(x, y, w, h, fill="white", stroke="#9aa7b5", r=8, sw=1.6, dash=""):
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{sw}" stroke-dasharray="{dash}"/>')


def line(x1, y1, x2, y2, c=INK, w=3, dash="", arrow=""):
    m = f' marker-end="url(#{arrow})"' if arrow else ""
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash}"{m}/>'


def house(x, y, c="#dfe8f2"):
    return (rect(x, y, 44, 34, c, r=1) + f'<path d="M{x - 6} {y} L{x + 22} {y - 25} L{x + 50} {y} Z" fill="#8ea3b8"/>'
            + rect(x + 17, y + 14, 11, 20, "#8ea3b8", "none", 0) + rect(x + 32, y + 8, 8, 8, "white", "#8ea3b8", 0, 1))


def motor(x, y, c, label, r=25):
    return (f'<circle cx="{x}" cy="{y}" r="{r}" fill="white" stroke="{c}" stroke-width="4"/>'
            + text(x, y + 8, "M", 22, c, bold=True) + text(x, y + r + 20, label, 14, GREY))


def meter(x, y):
    return (f'<circle cx="{x}" cy="{y}" r="15" fill="{AQUA}" stroke="white" stroke-width="2"/>'
            f'<path d="M{x - 8} {y + 4} A 9 9 0 0 1 {x + 8} {y + 4} M{x} {y + 4} L{x + 5} {y - 5}" '
            f'stroke="white" stroke-width="2.4" fill="none"/>')


def num(x, y, n, c=INK):
    return f'<circle cx="{x}" cy="{y}" r="14" fill="{c}"/>' + text(x, y + 6, str(n), 17, "white", bold=True)


def factory(x, y, w, h, title, stroke="#9aa7b5"):
    roof = f"M{x} {y}" + "".join(f" l0 -26 l{w / 4:.0f} 26" for _ in range(4)) + " Z"
    return (f'<path d="{roof}" fill="#c9d4df"/>' + rect(x, y, w, h, LIGHT, stroke, 2, 2)
            + text(x + w / 2, y + h - 12, title, 16, INK, bold=True))


def svg(name, w, h, body, top=0):
    marks = "".join(f'<marker id="{i}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" '
                    f'orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 Z" fill="{c}"/></marker>'
                    for i, c in (("o", ORANGE), ("a", AQUA), ("k", GREY)))
    (FIG / f"{name}.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 {top} {w} {h - top}" width="{w}" height="{h - top}" '
        f'font-family="DejaVu Sans"><defs>{marks}</defs><rect width="{w}" height="{h}" fill="white"/>{body}</svg>')


def network():
    Y = 235
    b = ""
    # υποσταθμός
    b += '<path d="M45 200 L62 90 L79 200 M50 165 L74 165 M54 135 L70 135 M36 112 L88 112" stroke="#666" stroke-width="3" fill="none"/>'
    b += line(62, 112, 62, 112) + rect(110, 175, 100, 120, "white", INK, 6, 2.4)
    b += '<circle cx="148" cy="235" r="20" fill="none" stroke="#191919" stroke-width="3"/><circle cx="172" cy="235" r="20" fill="none" stroke="#191919" stroke-width="3"/>'
    b += line(79, Y, 110, Y) + '<path d="M88 112 Q100 170 79 235" stroke="#191919" stroke-width="2.4" fill="none"/>'
    b += text(160, 322, "Υποσταθμός", 16, bold=True) + text(160, 342, "150 / 20 kV", 14, GREY)
    b += line(210, Y, 1150, Y, INK, 5) + text(256, Y - 10, "Γραμμή μέσης τάσης", 14, GREY, "start")
    # σπίτια
    for gx, n in ((395, 3), (840, 3)):
        b += line(gx + 85, Y, gx + 85, 172, INK, 3)
        b += "".join(house(gx + 62 * k, 136) for k in range(n))
        b += text(gx + 85, 96, "Κατοικίες", 16, bold=True)
    # βιομηχανίες
    b += line(370, Y, 370, 345, INK, 3) + factory(270, 372, 210, 150, "Βιομηχανία Α")
    b += line(370, 345, 370, 392, INK, 3) + line(320, 392, 425, 392, INK, 3) + line(320, 392, 320, 405) + line(425, 392, 425, 405)
    b += motor(320, 430, BLUE, "αντλία") + motor(425, 430, BLUE, "συμπιεστής")
    b += line(690, Y, 690, 345, INK, 3) + factory(545, 372, 280, 150, "Βιομηχανία Β", ORANGE)
    b += line(690, 345, 690, 392, INK, 3) + line(605, 392, 775, 392, INK, 3)
    for x in (605, 690, 775):
        b += line(x, 392, x, 405)
    b += motor(605, 430, BLUE, "ανεμιστήρας") + motor(690, 430, ORANGE, "μύλος") + motor(775, 430, BLUE, "αντλία")
    b += '<path d="M716 398 l12 -20 l12 20 z" fill="#f47230"/>' + text(728, 396, "!", 15, "white", bold=True)
    b += meter(370, 305) + meter(690, 305) + meter(232, Y)
    # επιβάρυνση
    b += line(664, 330, 664, 262, ORANGE, 5, arrow="o")
    b += line(650, 218, 500, 218, ORANGE, 5, arrow="o") + line(730, 218, 900, 218, ORANGE, 5, arrow="o")
    b += num(530, 402, 1, ORANGE) + num(690, 186, 2, ORANGE) + num(725, 305, 3, "#00856b")
    # κέντρο ελέγχου
    b += rect(905, 330, 270, 210, "#f0fbf8", AQUA, 10, 2.4)
    b += text(1040, 358, "Διαχειριστής δικτύου", 17, bold=True)
    b += rect(925, 376, 230, 62, "white", AQUA) + text(1040, 401, "Μοντέλο ML", 16, bold=True) + text(1040, 423, "μέτρηση − αναμενόμενη", 14, GREY)
    b += line(1040, 438, 1040, 464, AQUA, 4, arrow="a")
    b += rect(925, 468, 230, 56, "white", ORANGE) + text(1040, 491, "Ειδοποίηση, προστασία", 16, bold=True) + text(1040, 512, "ελεγχόμενη αποσύνδεση", 14, GREY)
    b += '<path d="M741 305 L865 305 L865 407 L918 407" stroke="#00b894" stroke-width="4" fill="none" stroke-dasharray="9 6" marker-end="url(#a)"/>'
    b += '<path d="M925 500 L834 500" stroke="#00b894" stroke-width="4" fill="none" stroke-dasharray="9 6" marker-end="url(#a)"/>'
    b += num(890, 345, 4, "#00856b")
    # υπόμνημα
    items = [(1, ORANGE, "Ένας κινητήρας παθαίνει βλάβη, π.χ. χάνει μία φάση, αλλά συνεχίζει να λειτουργεί."),
             (2, ORANGE, "Υπερφόρτωση γραμμής, βύθιση τάσης και ασυμμετρία φτάνουν σε όλους τους καταναλωτές."),
             (3, "#00856b", "Ο μετρητής στην παροχή της βιομηχανίας καταγράφει P, Q, ασυμμετρία και αρμονικές."),
             (4, "#00856b", "Το μοντέλο ειδοποιεί έγκαιρα, ώστε να προστατευτούν η γραμμή και η βιομηχανία.")]
    for k, (n, c, s) in enumerate(items):
        b += num(50, 580 + 34 * k, n, c) + text(76, 586 + 34 * k, s, 17, INK, "start")
    b += meter(1010, 580) + text(1034, 586, "μετρητής", 16, INK, "start")
    b += f'<circle cx="1010" cy="614" r="12" fill="white" stroke="{BLUE}" stroke-width="4"/>' + text(1034, 620, "υγιής κινητήρας", 16, INK, "start")
    b += f'<circle cx="1010" cy="648" r="12" fill="white" stroke="{ORANGE}" stroke-width="4"/>' + text(1034, 654, "με βλάβη", 16, INK, "start")
    svg("network", 1200, 705, b, 65)


def machine():
    """Τομή κινητήρα που κινεί αντλία, με τα σημεία βλάβης."""
    b = line(60, 110, 175, 110, ORANGE, 4) + line(60, 125, 175, 125, BLUE, 4) + line(60, 140, 175, 140, AQUA, 4)
    b += rect(175, 95, 60, 60, "#dfe5ec", INK, 4, 2)
    b += rect(170, 155, 420, 250, "#eef1f5", INK, 14, 2.4)
    b += rect(235, 172, 290, 52, "#e2a45f", INK, 4, 1.6) + rect(235, 336, 290, 52, "#e2a45f", INK, 4, 1.6)
    b += rect(250, 236, 260, 88, "#b9c6d4", INK, 4, 1.6)
    b += "".join(line(250, y, 510, y, "#6b7c8f", 3) for y in (250, 310))
    b += rect(120, 268, 620, 24, "#8593a1", INK, 3, 1.4)
    for x in (184, 548):
        for y in (250, 310):
            b += f'<circle cx="{x + 14}" cy="{y}" r="13" fill="white" stroke="{INK}" stroke-width="3"/>'
    b += rect(630, 252, 34, 56, "#6b7c8f", INK, 3) + rect(668, 252, 34, 56, "#6b7c8f", INK, 3)
    b += f'<path d="M830 130 L890 130 L890 190 A 92 92 0 1 1 762 216 Q790 190 830 188 Z" fill="#dcebfa" stroke="{INK}" stroke-width="2.4"/>'
    b += "".join(f'<path d="M820 280 q18 -34 {dx} {dy}" stroke="{BLUE}" stroke-width="7" fill="none"/>'
                 for dx, dy in ((50, -30), (-10, -60), (-55, -12), (-40, 40), (14, 58), (56, 28)))
    b += rect(735, 268, 85, 24, "#8593a1", INK, 0, 1.4)
    b += '<circle cx="820" cy="280" r="13" fill="#8593a1" stroke="#191919" stroke-width="2"/>'
    lab = [(40, 60, 110, 104, "1. Απώλεια φάσης", "start"), (330, 60, 380, 190, "2. Τύλιγμα στάτη", "middle"),
           (560, 100, 470, 246, "3. Μπάρα δρομέα", "start"), (90, 450, 192, 325, "4. Ρουλεμάν", "middle"),
           (560, 450, 664, 312, "5. Ζεύξη, ευθυγράμμιση", "middle"), (865, 450, 850, 330, "6. Πτερωτή, σπηλαίωση", "middle")]
    for x, y, x2, y2, s, an in lab:
        up = y < 200
        x1 = x + (70 if an == "start" else 0)
        b += line(x1, y + (8 if up else -20), x2, y2, GREY, 1.8) + f'<circle cx="{x2}" cy="{y2}" r="4.5" fill="{ORANGE}"/>'
        b += text(x, y, s, 18, INK, an, True)
    b += text(380, 432, "ΚΙΝΗΤΗΡΑΣ", 15, GREY) + text(820, 400, "ΑΝΤΛΙΑ", 15, GREY)
    svg("machine", 1000, 475, b)


def pipeline():
    b, y = "", 40
    boxes = [(10, "Μετρητής", "P, Q, I₂, THD\nτάση, κάθε 15 λεπτά", AQUA), (255, "Αναμενόμενη\nλειτουργία", "από ώρα, τάση\nκαι παραγωγή", BLUE),
             (500, "Υπόλοιπο", "μέτρηση − πρόβλεψη\nτώρα, 1 ώρα, 24 ώρες", BLUE), (745, "Ταξινομητής", "υγιής ή ποιο\nείδος βλάβης", BLUE),
             (990, "Ειδοποίηση", "όριο για λίγους\nψευδείς συναγερμούς", ORANGE)]
    for k, (x, t, s, c) in enumerate(boxes):
        b += rect(x, y, 200, 140, "white", c, 10, 2.6) + text(x + 100, y + 32, t, 18, INK, bold=True)
        b += text(x + 100, y + (86 if "\n" in t else 72), s, 14.5, GREY)
        if k:
            b += line(x - 42, y + 70, x - 6, y + 70, GREY, 4, arrow="k")
    b += rect(10, 215, 1180, 62, "#fff4ee", ORANGE, 10, 2, "7 5")
    b += text(600, 241, "Ξεχωριστά, στον ίδιο τον κινητήρα: τοπικό ρελέ για απώλεια φάσης", 17, INK, bold=True)
    b += text(600, 264, "I₂/I₁ > 30% για 20 ms, από τις κυματομορφές, χωρίς μηχανική μάθηση", 15, GREY)
    svg("pipeline", 1200, 290, b)


if __name__ == "__main__":
    network()
    machine()
    pipeline()
