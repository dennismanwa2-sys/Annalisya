// === Case file PDF writer ===
// Fern-style: plain, factual, sourced. Unknowns are shown, not hidden.
const PDFDocument = require("pdfkit");
const fs = require("fs");

const INK    = "#1a1a1a";
const MUTE   = "#6b6b6b";
const RULE   = "#c9c4b8";
const ACCENT = "#8a1c1c";
const AMBER  = "#7a5b00";   // unknowns — visually distinct on purpose

function hr(doc, { color = RULE, width = 0.75, before = 4, after = 8 } = {}) {
  doc.moveDown(before / 12);
  const y = doc.y;
  doc.save()
     .strokeColor(color).lineWidth(width)
     .moveTo(doc.page.margins.left, y)
     .lineTo(doc.page.width - doc.page.margins.right, y)
     .stroke()
     .restore();
  doc.y = y + after;
}

function buildCaseFilePdf(caseFile, outPath) {
  return new Promise((resolve, reject) => {
    try {
      const dir = "./casefiles";
      if (!fs.existsSync(dir)) fs.mkdirSync(dir);

      const safe = (caseFile.case_title || "case-file")
        .replace(/[^a-z0-9]+/gi, "-").replace(/^-|-$/g, "").toLowerCase();
      const path = outPath || `${dir}/${safe}-${Date.now()}.pdf`;

      const doc = new PDFDocument({
        size: "LETTER",
        margins: { top: 61, bottom: 58, left: 65, right: 65 },
        info: { Title: caseFile.case_title || "Case File" }
      });

      const stream = fs.createWriteStream(path);
      doc.pipe(stream);

      // ---- masthead ----
      doc.font("Helvetica-Bold").fontSize(8).fillColor(ACCENT)
         .text("CASE FILE", { characterSpacing: 1 });
      doc.moveDown(0.3);

      doc.font("Times-Bold").fontSize(22).fillColor(INK)
         .text(caseFile.case_title || "Untitled Case");

      if (caseFile.subtitle) {
        doc.moveDown(0.2);
        doc.font("Times-Italic").fontSize(11).fillColor(MUTE)
           .text(caseFile.subtitle);
      }

      doc.moveDown(0.4);
      if (caseFile.meta_line) {
        doc.font("Helvetica").fontSize(8).fillColor(MUTE)
           .text(caseFile.meta_line);
      }
      doc.font("Helvetica").fontSize(8).fillColor(MUTE)
         .text("Compiled from public record. Sources noted throughout.");

      hr(doc, { color: INK, width: 1.2, before: 8, after: 2 });
      hr(doc, { color: INK, width: 0.5, before: 0, after: 12 });

      // ---- sections ----
      for (const section of caseFile.sections || []) {
        doc.moveDown(0.6);
        doc.font("Helvetica-Bold").fontSize(11).fillColor(INK)
           .text((section.heading || "").toUpperCase(), { characterSpacing: 0.8 });
        hr(doc, { before: 2, after: 8 });

        for (const f of section.facts || []) {
          doc.font("Times-Roman").fontSize(10.5).fillColor(INK)
             .text(f.text, { align: "left", lineGap: 3 });
          if (f.source) {
            doc.moveDown(0.25);
            doc.font("Times-Italic").fontSize(8.5).fillColor(MUTE)
               .text(f.source, { indent: 14, lineGap: 1 });
          }
          doc.moveDown(0.5);
        }

        for (const u of section.unknowns || []) {
          doc.fillColor(AMBER);
          doc.font("Times-BoldItalic").fontSize(10.5)
             .text(`${u.label}: `, { continued: true });
          doc.font("Times-Italic").text(u.text, { lineGap: 3 });
          doc.moveDown(0.45);
        }
      }

      // ---- sourcing note ----
      if (caseFile.source_note) {
        // Anna sometimes sends a literal "\n" (backslash-n) instead of a real
        // line break; convert those to real newlines so they don't print as text.
        const note = String(caseFile.source_note)
          .replace(/\\n/g, "\n")     // literal backslash-n -> real newline
          .replace(/\n{3,}/g, "\n\n"); // collapse runs of blank lines

        doc.moveDown(0.8);
        hr(doc, { color: INK, width: 0.5, before: 2, after: 8 });
        doc.font("Times-Bold").fontSize(8.5).fillColor(MUTE)
           .text("On sources. ", { continued: true });
        doc.font("Times-Roman").fontSize(8.5)
           .text(note, { lineGap: 1.5 });
      }

      doc.end();

      stream.on("finish", () => {
        const kb = Math.round(fs.statSync(path).size / 1024);
        console.log(`Case file written: ${path} (${kb} KB)`);
        resolve({ saved: true, path, size_kb: kb });
      });
      stream.on("error", (e) => reject(e));
    } catch (e) {
      reject(e);
    }
  });
}

module.exports = { buildCaseFilePdf };