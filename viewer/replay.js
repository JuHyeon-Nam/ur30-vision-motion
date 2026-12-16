(() => {
  const scene = window.scene;
  const view = new window.Robot3D(document.querySelector("canvas"));
  const slider = document.querySelector("#frame");
  const play = document.querySelector("#play");
  const output = document.querySelector("output");
  const gap = document.querySelector("#gap");
  const last = scene.links.length - 1;
  slider.max = last;
  let running = false;
  let startTime;
  let requestedFrame;
  const duration = 6000;

  function update(time) {
    cancelAnimationFrame(requestedFrame);
    if (running) {
      slider.value = Math.min(last, Math.round(last * (time - startTime) / duration));
      if (slider.valueAsNumber === last) running = false;
    }
    const k = slider.valueAsNumber;
    gap.textContent = view.draw(scene, k).toFixed(1);
    output.value = Math.round(100 * k / last) + "%";
    play.textContent = running ? "일시 정지" : k === last ? "다시 재생" : "재생";
    if (running) requestedFrame = requestAnimationFrame(update);
  }

  play.onclick = () => {
    running = !running;
    const k = slider.valueAsNumber;
    startTime = performance.now() - (k === last ? 0 : duration * k / last);
    update(performance.now());
  };
  slider.oninput = () => { running = false; update(); };
  document.querySelector("#reset").onclick = () => { view.reset(); update(performance.now()); };
  for (const event of ["wheel", "pointermove"]) {
    view.c.addEventListener(event, () => { if (!running) update(); });
  }
  window.addEventListener("resize", () => { if (!running) update(); });
  update();
})();
