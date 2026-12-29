"""Create two fictional Finnish policy editions for offline reader exercises."""

from pathlib import Path

import fitz


OUT = Path(__file__).resolve().parent / ".example-data"
INK = (0.06, 0.19, 0.25)
ORIGIN = "Kuvitteellinen Hattarasaaren harjoituskunta"
NOTICE = "Harjoitusaineisto. Kaikki tiedot on keksitty. Ei viranomaisohje."


def sections(new):
    """Two deliberately different practice editions, each with two pages."""
    return [
        (
            "Palvelut kotona",
            [
                (
                    "1.1 Tilapäinen kotihoito",
                    [
                        "Tilapäisen kotihoidon kesto on enintään "
                        + ("18 vuorokautta" if new else "12 vuorokautta")
                        + " yhtä hoitojaksoa kohden.",
                        "Käynneistä sovitaan asiakkaan kanssa ennen jakson alkua.",
                        "Käyntiä ei voi varata sunnuntaille."
                        if new
                        else "Käynnin voi varata sunnuntaille.",
                    ],
                ),
                (
                    "1.2 Ateriapalvelu",
                    [
                        "Ateriapalvelun avaimen toimittamista koskeva ehto "
                        + (
                            "sallii avaimen luovutuksen sijasta kertakäyttöisen ovikoodin."
                            if new
                            else "edellyttää avaimen luovuttamista keittiön palvelupisteeseen."
                        ),
                        "Lounas toimitetaan asiakkaan kotiin ennen iltapäivää.",
                        "Keittiö vastaa ovikoodin poistamisesta toimituksen jälkeen."
                        if new
                        else "Palvelupiste antaa asiakkaalle paperisen kuitin.",
                    ],
                ),
            ],
        ),
        (
            "Matkat ja saattajat",
            [
                (
                    "2.1 Kuljetuspalvelu",
                    [
                        "Kuljetuspalvelun yhdensuuntaisten matkojen enimmäismäärä on "
                        + ("14" if new else "6")
                        + " matkaa kuukaudessa.",
                        "Meno ja paluu lasketaan erillisiksi matkoiksi.",
                        "Kuljettaja tarkistaa matkalipun ennen lähtöä."
                        if new
                        else "Asiakas vahvistaa varauksen puhelimitse.",
                    ],
                ),
                (
                    "2.2 Saattajan matka",
                    [
                        "Kuljetuspalvelun saattajan maksu on "
                        + ("2 euroa" if new else "7 euroa")
                        + " yhdeltä matkalta.",
                        "Saattaja ilmoittaa lähtöpaikan matkan varaajalle.",
                        "Asiakas vahvistaa varauksen puhelimitse."
                        if new
                        else "Kuljettaja tarkistaa matkalipun ennen lähtöä.",
                    ],
                ),
            ],
        ),
    ]


def edition(new):
    date = "1.9.2032" if new else "1.1.2032"
    accent = (0.02, 0.39, 0.34) if new else (0.20, 0.33, 0.54)
    with fitz.open() as pdf:
        pdf.set_metadata(
            {
                "title": f"Hattarasaaren palvelut {date} alkaen (kuvitteellinen)",
                "author": ORIGIN,
                "subject": NOTICE,
                "keywords": "fiktiivinen, harjoitus, fictional example",
            }
        )
        for number, (title, items) in enumerate(sections(new), 1):
            page = pdf.new_page(width=595, height=842)

            def label(x, y, text, size, font, color):
                page.insert_text(
                    (x, y), text, fontsize=size, fontname=font, color=color
                )

            page.draw_rect((0, 0, 595, 10), color=None, fill=accent)
            label(50, 56, ORIGIN.upper(), 11, "hebo", accent)
            label(50, 118, title, 30, "tibo", INK)
            if number == 1:
                label(50, 151, f"Voimassa {date} alkaen", 14, "helv", INK)
            else:
                label(50, 151, "Harjoituskunnan palveluopas", 14, "helv", INK)
            page.draw_line((50, 180), (545, 180), color=accent)

            for index, (heading, paragraphs) in enumerate(items):
                y = 230 + index * 257
                label(50, y, heading, 19, "hebo", accent)
                for line in paragraphs:
                    fit = page.insert_textbox(
                        (50, y + 20, 545, y + 69),
                        line,
                        fontsize=14,
                        lineheight=1.35,
                        fontname="helv",
                        color=INK,
                    )
                    if fit < 0:
                        raise ValueError(f"Text does not fit on page {number}")
                    y += 59
            page.draw_rect((50, 745, 545, 798), color=None, fill=(0.94, 0.96, 0.97))
            label(64, 776, NOTICE, 11, "hebo", INK)
            label(516, 776, str(number), 11, "hebo", accent)
        return pdf.tobytes(deflate=True, no_new_id=True)


def main():
    files = {OUT / "old.pdf": edition(False), OUT / "new.pdf": edition(True)}
    if any(path.exists() for path in files):
        raise SystemExit(f"Example PDF already exists in {OUT}. No files replaced.")
    OUT.mkdir(exist_ok=True)
    for path, content in files.items():
        with path.open("xb") as f:
            f.write(content)
    print(f"Created two fictional Finnish editions in {OUT}")


if __name__ == "__main__":
    main()
