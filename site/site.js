/** Light/dark switch and the "you are here" mark in the contents list. */
const root = document.documentElement;
const button = document.querySelector(".theme");
const name = () => (button.textContent = root.dataset.theme === "dark" ? "Light" : "Dark");
button.addEventListener("click", () => {
  root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
  try { localStorage.setItem("theme", root.dataset.theme); } catch {}
  name();
  dispatchEvent(new Event("themechange"));
});
name();

const links = [...document.querySelectorAll(".toc a")];
const heads = links.map((a) => document.querySelector(a.hash));
const mark = () => {
  let now = heads.findLastIndex((h) => h.getBoundingClientRect().top < 140);
  if (scrollY + innerHeight > root.scrollHeight - 4) now = links.length - 1;
  links.forEach((a, i) => (i === now ? a.setAttribute("aria-current", "true") : a.removeAttribute("aria-current")));
};
if (links.length) {
  addEventListener("scroll", mark, { passive: true });
  mark();
}
