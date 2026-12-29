let fi = false,
  files = {},
  result,
  active = "search",
  generation = 0,
  refs = [],
  kind = "changed",
  limit = 10;
const tr = (a, b) => (fi ? b : a);
const questions = [
  ["Home care", "Kotihoito", "Miten tilapäisen kotihoidon kesto muuttui?"],
  [
    "Trips",
    "Matkat",
    "Miten kuljetuspalvelun yhdensuuntaisten matkojen enimmäismäärä kuukaudessa muuttui?",
  ],
  ["Companion", "Saattaja", "Miten kuljetuspalvelun saattajan maksu muuttui?"],
  [
    "Meal delivery",
    "Ateriapalvelu",
    "Miten ateriapalvelun avaimen toimittamista koskeva ehto muuttui?",
  ],
];
const kinds = {
  changed: ["Changed", "Muokattu"],
  moved: ["Moved", "Siirretty"],
  added: ["Added", "Lisätty"],
  removed: ["Earlier only", "Vain aiemmassa"],
};
const title = (d) => d.date || d.file;
function passage(d, p, other) {
  if (!p || !p.quote)
    return '<p class="minor">' + tr("No matching passage", "Ei vastaavaa otetta") + "</p>";
  const n =
    refs.push({ id: d.id, page: p.page, quote: p.quote, file: d.file, sha256: d.sha256 }) - 1;
  const words = (s) => s.toLocaleLowerCase("fi").match(/[\p{L}\d]+/gu) || [];
  const set = new Set(words(other?.quote || ""));
  const quote = p.quote
    .split(/([\p{L}\d]+)/gu)
    .map((w) =>
      other?.quote && words(w).length && !set.has(w.toLocaleLowerCase("fi"))
        ? "<mark>" + esc(w) + "</mark>"
        : esc(w),
    )
    .join("");
  return (
    '<div class="stack"><div lang="fi" class="quote">' +
    quote +
    '</div><div class="between"><span class="minor">' +
    esc(p.section || d.file) +
    '</span><button data-ref="' +
    n +
    '">' +
    tr("Open p. ", "Avaa s. ") +
    esc(p.page) +
    " ↗</button></div></div>"
  );
}
async function openPage(n) {
  const ref = refs[n];
  const r = await api({ ...files, ...ref, op: "page" });
  $("#pageTitle").textContent = ref.file + " · " + r.page;
  $("#text").textContent = r.text;
  $("#match").textContent = r.matched
    ? tr("Passage located", "Ote paikannettu")
    : tr("Confirm the passage manually", "Tarkista ote käsin");
  $("#image").src = r.image;
  $("#viewer").showModal();
  $("#viewer").scrollTop = 0;
}
function card(d, p, other, i) {
  let extra = "";
  if (p?.hits?.length > 1) {
    const adjacent = p.hits
      .slice(1)
      .find((h) => h.section === p.section && h.page === p.page && /[.!?]$/.test(h.quote));
    if (adjacent)
      extra =
        '<div class="support"><p class="label">' +
        tr("Also on this page", "Samalla sivulla") +
        "</p>" +
        passage(d, adjacent) +
        "</div>";
    const rest = p.hits.slice(1).filter((h) => h !== adjacent);
    if (rest.length)
      extra +=
        "<details><summary>" +
        tr("More passages", "Muita otteita") +
        " · " +
        rest.length +
        "</summary>" +
        rest.map((h) => passage(d, h)).join("") +
        "</details>";
  }
  return (
    '<article class="panel stack side side' +
    (i % 2) +
    '"><div class="between"><h2>' +
    esc(title(d)) +
    '</h2><span class="label">' +
    esc(d.file) +
    "</span></div>" +
    (p?.abstained
      ? "<p>" +
        tr(
          "Insufficient evidence in this edition.",
          "Tästä versiosta ei löytynyt riittävää näyttöä.",
        ) +
        "</p>"
      : passage(d, p, other)) +
    extra +
    "</article>"
  );
}
function paint() {
  $("#examples").innerHTML = questions
    .map(([en, f], i) => '<button data-q="' + i + '">' + tr(en, f) + "</button>")
    .join("");
  if (!result) return;
  refs = [];
  const { documents: docs, answers, changes } = result;
  $("#editions").innerHTML = docs
    .map(
      (d) =>
        '<span class="edition">' +
        esc(title(d)) +
        " · " +
        d.pages +
        " " +
        tr("pages", "sivua") +
        "</span>",
    )
    .join("");
  $("#notes").textContent = (result.warnings || []).join(" ");
  $("#compare").disabled = docs.length !== 2 || result.skipped>0;
  $("#examples").hidden = Object.keys(files).length > 0;
  $("#demo").hidden = !result.training_example;
  $(".scope>p").hidden = !result.historical_example;
  $("#answers").classList.toggle("selected", active === "search");
  $("#compare").classList.toggle("selected", active === "compare");
  $("#method").textContent = changes
    ? tr("Candidate matches · check context", "Alustavat vastaavuudet · tarkista asiayhteys")
    : result.method;
  let html = "";
  if (answers) {
    html =
      '<div class="pair">' +
      answers
        .map((a, i) => card(docs[i], a, answers.length === 2 ? answers[1 - i] : null, i))
        .join("") +
      "</div>";
  } else {
    let list = changes.filter((c) => c.kind === kind);
    const flagged = changes.filter((c) => c.negation_changed);
    if (kind === "neg") list = flagged;
    html =
      '<div class="row">' +
      Object.entries(kinds)
        .map(
          ([k, l]) =>
            '<button data-kind="' +
            k +
            '" class="' +
            (k === kind ? "selected" : "") +
            '">' +
            tr(...l) +
            " · " +
            changes.filter((c) => c.kind === k).length +
            "</button>",
        )
        .join("") +
      "</div>";
    html +=
      '<div><button data-kind="neg" class="' +
      (kind === "neg" ? "selected" : "") +
      '">' +
      tr("Check negations", "Tarkista kiellot") +
      " · " +
      flagged.length +
      "</button></div>";
    if (!list.length)
      html += "<p>" + tr("No items in this category.", "Ei osumia tässä ryhmässä.") + "</p>";
    html += list
      .slice(0, limit)
      .map(
        (c) =>
          '<div class="pair">' +
          card(docs[0], c.old, c.new, 0) +
          card(docs[1], c.new, c.old, 1) +
          "</div>",
      )
      .join("");
    if (list.length > limit)
      html += '<button id="more">' + tr("Show more", "Näytä lisää") + "</button>";
  }
  $("#results").innerHTML =
    html +
    '<p class="minor">' +
    tr(
      "Highlights show words unique to one excerpt. Check the full page for exceptions.",
      "Korostus näyttää vain toisessa otteessa esiintyvät sanat. Tarkista poikkeukset koko sivulta.",
    ) +
    "</p>";
}
async function ask(op = "search", input = files) {
  const seq = ++generation;
  const args = { ...input, op, question: $("#question").value, semantic: $("#lsa").checked };
  $("#export").disabled = true;
  try {
    const v = await api(args, !!args.semantic || !!args.path || !!args.old);
    if (seq !== generation) return;
    files = input;
    active = op;
    result = v;
    limit = 10;
    kind = "changed";
    paint();
  } finally {
    $("#export").disabled = !result;
  }
}
$("#search").onsubmit = (e) => {
  e.preventDefault();
  ask();
};
$("#answers").onclick = () => ask();
$("#compare").onclick = () => ask("compare");
$("#examples").onclick = (e) => {
  if (e.target.dataset.q != null) {
    $("#question").value = questions[+e.target.dataset.q][2];
    ask();
  }
};
$("#results").onclick = (e) => {
  const b = e.target;
  if (b.dataset.ref != null) openPage(+b.dataset.ref);
  if (b.dataset.kind) {
    kind = b.dataset.kind;
    limit = 10;
    paint();
  }
  if (b.id === "more") {
    limit += 10;
    paint();
  }
};
$("#export").onclick = () => save("excerpts.json", result);
$("#source").onclick = () => $("#files").showModal();
$$(".close").forEach((b) => (b.onclick = () => b.closest("dialog").close()));
$("#selectfiles").onsubmit = (e) => {
  e.preventDefault();
  const input = Object.fromEntries(
    ["old", "new", "path"].map((k) => [k, $("#" + k).value.trim()]).filter((p) => p[1]),
  );
  if ((input.path && (input.old || input.new)) || !input.old !== !input.new)
    return fail(tr("Choose a pair or one path.", "Valitse versioiden pari tai yksi polku."));
  $("#files").close();
  ask("search", input);
};
$("#question").value = questions[0][2];
langSwitch((v) => {
  fi = v;
  paint();
});
ask();
