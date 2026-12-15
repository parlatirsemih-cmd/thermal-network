// MathJax settings for the notes site (D-021). pymdownx.arithmatex writes
// inline math as \( ... \) and display math as \[ ... \], inside elements of
// class "arithmatex"; MathJax typesets only those elements.
window.MathJax = {
  tex: {
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true,
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex",
  },
};

// Typeset again whenever the theme loads a page without a full reload.
document$.subscribe(() => {
  if (MathJax.typesetPromise) {
    MathJax.typesetPromise();
  }
});
