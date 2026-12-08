// Static stand-in for the FastAPI panel. It answers the same /api calls that
// panel.js makes, from the data in data.js. Decisions only change this tab's
// copy of the queue; reloading the page starts over.
(function () {
  const data = window.DEMO_DATA;
  let queue = data.queue.items.slice();
  const reply = (body, status) => new Response(JSON.stringify(body), {
    status: status || 200, headers: {"Content-Type": "application/json"}});
  const realFetch = window.fetch.bind(window);
  window.fetch = async function (url, opts) {
    const u = String(url);
    const method = ((opts && opts.method) || "GET").toUpperCase();
    if (u === "/api/queue") return reply({items: queue});
    let m = u.match(/^\/api\/item\/(\d+)$/);
    if (m && method === "GET") {
      const item = data.items[m[1]];
      return item ? reply(item) : reply({detail: "no review item"}, 404);
    }
    m = u.match(/^\/api\/item\/(\d+)\/decision$/);
    if (m && method === "POST") {
      const body = JSON.parse((opts && opts.body) || "{}");
      if (body.action === "reject" && !body.rejection_reason)
        return reply({detail: "rejection_reason is required to reject"}, 422);
      const before = queue.length;
      queue = queue.filter((i) => String(i.job_version_id) !== m[1]);
      if (queue.length === before) return reply({detail: "already decided"}, 409);
      return reply({ok: true, status: body.action});
    }
    m = u.match(/^\/api\/item\/(\d+)\/brief$/);
    if (m && method === "PUT") {
      const body = JSON.parse((opts && opts.body) || "{}");
      if (data.items[m[1]]) data.items[m[1]].brief = body.brief;
      return reply({ok: true});
    }
    return realFetch(url, opts);
  };
  // On a phone the detail pane sits under the queue, so bring it into view.
  document.addEventListener("click", (e) => {
    if (e.target.closest && e.target.closest(".queue-btn") && window.innerWidth < 760) {
      setTimeout(() => document.getElementById("detail").scrollIntoView({behavior: "smooth"}), 200);
    }
  });
})();
