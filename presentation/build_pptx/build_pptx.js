// Колода как набор картинок слайдов 1920×1080 с заметками докладчика и разделами.
// node build_pptx.js slides.json png_dir out.pptx   (нужен `npm install pptxgenjs` рядом со скриптом)
const pptxgen = require("pptxgenjs");
const fs = require("fs");
const [, , slidesJson, pngDir, outFile] = process.argv;
const { title, slides } = JSON.parse(fs.readFileSync(slidesJson, "utf8"));
const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10" × 5.625"
pres.title = title;
pres.subject = "Промежуточные итоги по методу DistFuse";
pres.author = "DistFuse";
for (const s of slides) {
  if (s.startsSection) pres.addSection({ title: s.section });
  const slide = pres.addSlide({ sectionTitle: s.section });
  slide.addImage({ path: `${pngDir}/${s.id}.png`, x: 0, y: 0, w: 10, h: 5.625, altText: s.title });
  if (s.notes) slide.addNotes(s.notes);
}
pres.writeFile({ fileName: outFile }).then(f => console.log("записан", f));
