(function () {
  "use strict";

  function setupNavigation() {
    var toggle = document.querySelector(".nav-toggle");
    var navigation = document.getElementById("site-navigation");
    if (!toggle || !navigation) return;

    function setOpen(open) {
      navigation.classList.toggle("is-open", open);
      toggle.setAttribute("aria-expanded", String(open));
    }

    // Responsive CSS controls visibility; links remain available without JS.
    navigation.removeAttribute("hidden");
    document.documentElement.classList.add("js");
    setOpen(false);

    toggle.addEventListener("click", function () {
      setOpen(toggle.getAttribute("aria-expanded") !== "true");
    });

    navigation.addEventListener("click", function (event) {
      if (event.target.closest("a")) setOpen(false);
    });

    document.addEventListener("click", function (event) {
      if (!navigation.contains(event.target) && !toggle.contains(event.target)) {
        setOpen(false);
      }
    });

    document.addEventListener("keydown", function (event) {
      if (event.key === "Escape" && toggle.getAttribute("aria-expanded") === "true") {
        setOpen(false);
        toggle.focus();
      }
    });
  }

  function canonicalURL(value) {
    if (!value) return null;
    try {
      return new URL(value, document.baseURI).href;
    } catch (error) {
      return null;
    }
  }

  function hasOnlyChild(element, child) {
    return Array.from(element.childNodes).every(function (node) {
      return node === child || node.nodeType === 8 ||
        (node.nodeType === 3 && node.textContent.trim() === "");
    });
  }

  function setupImages(article) {
    var coverURL = article && canonicalURL(article.getAttribute("data-cover-src"));
    var duplicateRemoved = false;

    document.querySelectorAll(".prose img").forEach(function (image) {
      if (!duplicateRemoved && coverURL && article.contains(image) &&
          !image.closest(".gist") && canonicalURL(image.getAttribute("src")) === coverURL) {
        var wrapper = image.parentElement;
        var imageOnly = wrapper;
        if (wrapper.tagName === "A" && hasOnlyChild(wrapper, image)) {
          wrapper = wrapper.parentElement;
        } else {
          imageOnly = image;
        }

        if (wrapper && wrapper.tagName === "P" && hasOnlyChild(wrapper, imageOnly)) {
          wrapper.remove();
          duplicateRemoved = true;
          return;
        }
      }

      image.loading = "lazy";
      image.decoding = "async";
    });
  }

  function setupCodeCopy() {
    document.querySelectorAll(".prose pre").forEach(function (pre) {
      if (pre.closest(".gist") || pre.querySelector(".code-copy")) return;

      var code = pre.querySelector("code");
      var text = (code || pre).textContent;
      var button = document.createElement("button");
      var canCopy = Boolean(navigator.clipboard && navigator.clipboard.writeText);
      var resetTimer;
      button.type = "button";
      button.className = "code-copy";
      button.setAttribute("aria-live", "polite");

      function setLabel(label) {
        button.textContent = label;
        button.setAttribute("aria-label", label === "Copy" ? "Copy code" :
          label === "Copied" ? "Code copied" : "Select code for copying");
      }

      function selectCode() {
        var selection = window.getSelection();
        if (!selection) return;
        var range = document.createRange();
        range.selectNodeContents(code || pre);
        if (!code) range.setEndBefore(button);
        selection.removeAllRanges();
        selection.addRange(range);
      }

      setLabel(canCopy ? "Copy" : "Select code");
      pre.appendChild(button);

      button.addEventListener("click", async function () {
        window.clearTimeout(resetTimer);
        if (!canCopy) {
          selectCode();
          return;
        }
        try {
          await navigator.clipboard.writeText(text);
          setLabel("Copied");
          resetTimer = window.setTimeout(function () { setLabel("Copy"); }, 2000);
        } catch (error) {
          canCopy = false;
          setLabel("Select code");
          selectCode();
        }
      });
    });
  }

  function setupTables() {
    document.querySelectorAll(".prose table").forEach(function (table) {
      if (table.closest(".gist, .table-scroll")) return;
      var wrapper = document.createElement("div");
      wrapper.className = "table-scroll";
      wrapper.setAttribute("role", "region");
      wrapper.setAttribute("aria-label", "Scrollable table");
      wrapper.tabIndex = 0;
      table.parentNode.insertBefore(wrapper, table);
      wrapper.appendChild(table);
    });
  }

  function setupReadingProgress(article) {
    var progress = document.querySelector("[data-reading-progress]");
    if (!article || !progress) return;
    var scheduled = false;
    progress.max = 100;

    function update() {
      var bounds = article.getBoundingClientRect();
      var viewport = window.innerHeight || document.documentElement.clientHeight;
      var distance = bounds.height - viewport;
      var percentage = distance > 0 ? (-bounds.top / distance) * 100 :
        (bounds.bottom <= viewport ? 100 : 0);
      progress.value = Math.min(100, Math.max(0, percentage));
      scheduled = false;
    }

    function scheduleUpdate() {
      if (!scheduled) {
        scheduled = true;
        window.requestAnimationFrame(update);
      }
    }

    window.addEventListener("scroll", scheduleUpdate, { passive: true });
    window.addEventListener("resize", scheduleUpdate);
    window.addEventListener("load", scheduleUpdate);
    article.addEventListener("load", scheduleUpdate, true);
    update();
  }

  function initialize() {
    var article = document.getElementById("post-page");
    setupNavigation();
    setupImages(article);
    setupCodeCopy();
    setupTables();
    setupReadingProgress(article);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initialize, { once: true });
  } else {
    initialize();
  }
}());
