import { readdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename, join, resolve } from "node:path";
import { REPO } from "./results.ts";

export const CORPUS_FILE = resolve(REPO, "corpus/documents.jsonl");

export interface Document {
  path: string;
  text: string;
}

const LINK_LIST_SECTIONS = /^#{2,4}\s*(원문 정보|영상 정보|더 읽어보기|참고 자료|추천 학습 자료|다음 학습|학습 진행 현황|진행 현황|References|Next Learning)/;

function dropLinkListSections(markdown: string): string {
  let skipLevel = 0;
  return markdown
    .split("\n")
    .filter((line) => {
      const level = /^(#{1,6})\s/.exec(line)?.[1].length ?? 0;
      if (level > 0 && (skipLevel === 0 || level <= skipLevel)) skipLevel = LINK_LIST_SECTIONS.test(line) ? level : 0;
      return skipLevel === 0;
    })
    .join("\n");
}

export function toPlainText(markdown: string): string {
  const withoutBlocks = markdown
    .replace(/^---\n[\s\S]*?\n---\n/, "")
    .replace(/<!--[\s\S]*?-->/g, "")
    .replace(/^ {0,8}(```+|~~~+)[\s\S]*?^ {0,8}\1[ \t]*$/gm, "")
    .replace(/<div class="deck-source"[\s\S]*$/, "")
    .replace(/<(figure|svg|style|script|table)\b[\s\S]*?<\/\1>/g, "");
  return dropLinkListSections(withoutBlocks)
    .replace(/^#{1,6}\s.*$/gm, "")
    .replace(/^\s*>?\s*\|.*$/gm, "")
    .replace(/(?: —| -)? ?\[\[[^\]]*\](?:\([^)]*\)\]|\]\([^)]*\))/g, "")
    .replace(/!\[[^\]]*\]\([^)]*\)/g, "")
    .replace(/\[([^\]]*)\]\([^)]*\)/g, "$1")
    .replace(/\{% (?:end)?raw %\}/g, "")
    .replace(/https?:\/\/\S+/g, "")
    .replace(/<\/?[a-zA-Z][^>\n]*>/g, "")
    .replace(/&[a-z]+;/g, " ")
    .replace(/^[ \t]*(?:>[ \t]*)*(?:(?:[-*+]|\d+\.)[ \t]+)?(?:\[[ xX]\][ \t]+)?/gm, "")
    .replace(/\*\*|__|`|\$\$/g, "")
    .replace(/(^|\s)\*(\S[^*\n]*)\*/g, "$1$2")
    .replace(/[ \t]+/g, " ")
    .replace(/ ?\n ?/g, "\n")
    .replace(/\n+/g, "\n")
    .trim();
}

export function readCorpus(): Document[] {
  return readFileSync(CORPUS_FILE, "utf8").trimEnd().split("\n").map((line) => JSON.parse(line) as Document);
}

export function documentsIn(folder: string): Document[] {
  const root = resolve(folder);
  return readdirSync(root, { recursive: true, encoding: "utf8" })
    .filter((file) => file.endsWith(".md"))
    .map((file) => ({ file, path: join(basename(root), file) }))
    .sort((a, b) => (a.path < b.path ? -1 : 1))
    .map(({ file, path }) => ({ path, text: toPlainText(readFileSync(join(root, file), "utf8")) }));
}

function main(): void {
  const folder = process.argv[2];
  if (!folder) throw new Error("usage: npm run corpus -- <folder of Markdown files>");
  const documents = documentsIn(folder);
  if (documents.length === 0) throw new Error(`no Markdown files in ${folder}`);
  writeFileSync(CORPUS_FILE, documents.map((d) => JSON.stringify(d)).join("\n") + "\n");
  const characters = documents.reduce((sum, d) => sum + d.text.length, 0);
  console.log(`${documents.length} documents, ${characters.toLocaleString("en-US")} characters`);
}

if (import.meta.main) main();
