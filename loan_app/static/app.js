(() => {
  const form = document.getElementById('loan-form');
  const inr = new Intl.NumberFormat('en-IN', { maximumFractionDigits: 0 });
  const money = v => '₹ ' + inr.format(Math.round(v));
  const $ = id => document.getElementById(id);

  const PRESETS = {
    strong:     { age:36, gender:1, married:1, dependents:1, education:2, self_employed:0, employment_years:10, area_type:2,
                  applicant_income:95000, coapplicant_income:40000, savings_balance:1500000, property_value:6000000,
                  credit_score:790, existing_emi:6000, existing_loans:1, past_defaults:0,
                  loan_amount:2500000, loan_term_months:240, interest_rate:8.0 },
    borderline: { age:33, gender:0, married:1, dependents:2, education:1, self_employed:1, employment_years:6, area_type:1,
                  applicant_income:48000, coapplicant_income:12000, savings_balance:200000, property_value:2200000,
                  credit_score:665, existing_emi:9000, existing_loans:2, past_defaults:0,
                  loan_amount:2300000, loan_term_months:180, interest_rate:11.5 },
    risky:      { age:29, gender:0, married:0, dependents:2, education:1, self_employed:1, employment_years:3, area_type:0,
                  applicant_income:28000, coapplicant_income:0, savings_balance:40000, property_value:300000,
                  credit_score:540, existing_emi:6000, existing_loans:3, past_defaults:1,
                  loan_amount:1500000, loan_term_months:60, interest_rate:15.5 }
  };

  const val = name => {
    const v = parseFloat(form.elements[name].value);
    return Number.isFinite(v) ? v : NaN;
  };

  const words = v => {
    if (!Number.isFinite(v) || v <= 0) return '';
    if (v >= 1e7) return (v / 1e7).toFixed(2).replace(/\.?0+$/, '') + ' crore';
    if (v >= 1e5) return (v / 1e5).toFixed(2).replace(/\.?0+$/, '') + ' lakh';
    return '';
  };

  const emi = (p, rate, n) => {
    const r = rate / 1200;
    if (!(p > 0) || !(n > 0)) return NaN;
    if (r === 0) return p / n;
    const f = Math.pow(1 + r, n);
    return p * r * f / (f - 1);
  };

  /* ---- live snapshot ---- */
  function updateHints() {
    form.querySelectorAll('[data-money]').forEach(inp => {
      const hint = form.querySelector(`[data-hint="${inp.name}"]`);
      const v = parseFloat(inp.value);
      hint.textContent = Number.isFinite(v) && v > 0 ? money(v) + (words(v) ? ' (' + words(v) + ')' : '') : '';
    });
  }

  function updateSnapshot() {
    const total = (val('applicant_income') || 0) + (val('coapplicant_income') || 0);
    const loan = val('loan_amount'), rate = val('interest_rate'), n = val('loan_term_months');
    const e = emi(loan, rate, n);
    const exist = val('existing_emi') || 0;
    const prop = val('property_value');

    $('m-income').textContent = total > 0 ? money(total) : '-';
    $('m-emi').textContent = Number.isFinite(e) ? money(e) : '-';
    $('m-dti').textContent = Number.isFinite(e) && total > 0 ? Math.round((exist + Math.round(e)) / total * 100) + '%' : '-';
    $('m-lti').textContent = loan > 0 && total > 0 ? (loan / (total * 12)).toFixed(1) + 'x' : '-';
    $('m-ltv').textContent = loan > 0 && prop > 0 ? Math.round(loan / prop * 100) + '%' : (loan > 0 && prop === 0 ? 'No property' : '-');
  }

  form.addEventListener('input', e => {
    const field = e.target.closest('.field');
    if (field) { field.classList.remove('invalid'); const m = field.querySelector('.err'); if (m) m.textContent = ''; }
    updateHints(); updateSnapshot();
  });

  /* ---- presets ---- */
  function fill(data) {
    Object.entries(data).forEach(([k, v]) => { if (form.elements[k]) form.elements[k].value = v; });
    clearErrors(); updateHints(); updateSnapshot(); $('result').hidden = true;
  }
  document.querySelectorAll('[data-preset]').forEach(b => b.addEventListener('click', () => fill(PRESETS[b.dataset.preset])));
  $('clear-btn').addEventListener('click', () => { form.reset(); clearErrors(); updateHints(); updateSnapshot(); $('result').hidden = true; });

  function clearErrors() {
    $('form-msg').textContent = '';
    form.querySelectorAll('.field.invalid').forEach(f => f.classList.remove('invalid'));
    form.querySelectorAll('.err').forEach(e => e.textContent = '');
  }
  function showErrors(errors) {
    let first = null;
    Object.entries(errors).forEach(([name, msg]) => {
      const slot = form.querySelector(`[data-err="${name}"]`);
      if (!slot) return;
      slot.textContent = msg;
      const field = slot.closest('.field'); field.classList.add('invalid');
      if (!first) first = field.querySelector('input,select');
    });
    $('form-msg').textContent = 'Fix the highlighted fields and try again.';
    if (first) first.focus();
  }

  /* ---- submit ---- */
  form.addEventListener('submit', async ev => {
    ev.preventDefault();
    clearErrors();

    const payload = {};
    const missing = {};
    Array.from(form.elements).forEach(el => {
      if (!el.name) return;
      if (el.value === '') missing[el.name] = 'This field is required.';
      payload[el.name] = el.value;
    });
    if (Object.keys(missing).length) { showErrors(missing); return; }

    const btn = $('submit-btn');
    btn.disabled = true; btn.textContent = 'Checking…';
    try {
      const res = await fetch('/api/predict', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
      const data = await res.json();
      if (!res.ok || !data.ok) { showErrors(data.errors || {}); if (!data.errors) $('form-msg').textContent = 'Something went wrong. Try again.'; return; }
      render(data);
    } catch (err) {
      $('form-msg').textContent = 'Could not reach the server. Check that the app is running.';
    } finally {
      btn.disabled = false; btn.textContent = 'Check eligibility';
    }
  });

  /* ---- render result ---- */
  function render(d) {
    const box = $('result');
    box.hidden = false;
    box.classList.toggle('is-yes', d.eligible);
    box.classList.toggle('is-no', !d.eligible);

    $('r-kicker').textContent = 'Model prediction';
    $('r-verdict').textContent = d.eligible ? 'Eligible for this loan' : 'Not eligible for this loan';

    const pct = Math.round(d.probability * 100);
    $('r-fill').style.width = '0%';
    requestAnimationFrame(() => requestAnimationFrame(() => { $('r-fill').style.width = pct + '%'; }));
    $('r-pct').textContent = pct + '%';
    const confText = { strong: 'a clear result', moderate: 'a moderately clear result', borderline: 'close to the cut-off' }[d.confidence];
    $('r-conf').textContent = confText;
    $('r-meter').setAttribute('aria-label', `Approval likelihood ${pct} percent, threshold 50 percent`);

    const list = $('r-signals'); list.replaceChildren();
    d.signals.forEach(s => {
      const li = document.createElement('li');
      const dot = Object.assign(document.createElement('span'), { className: 'dot ' + s.status });
      const nm = Object.assign(document.createElement('span'), { className: 'sig-name', textContent: s.name });
      const vl = Object.assign(document.createElement('span'), { className: 'sig-val', textContent: s.value });
      const nt = Object.assign(document.createElement('span'), { className: 'sig-note', textContent: s.note });
      li.append(dot, nm, vl, nt); list.append(li);
    });

    const notes = $('r-notes'); notes.replaceChildren();
    d.notes.forEach(t => { const li = document.createElement('li'); li.textContent = t; notes.append(li); });

    if (window.matchMedia('(max-width: 900px)').matches) box.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  /* ---- model card ---- */
  const nice = n => n.replace(/_/g, ' ');
  fetch('/api/model-info').then(r => r.json()).then(m => {
    const top = m.top_factors.slice(0, 4).map(f => nice(f.feature)).join(', ');
    $('model-card').innerHTML = '';
    const p = document.createElement('p'); p.style.margin = 0;
    p.innerHTML = `<b>About the model:</b> ${m.algorithm} with ${m.trees} trees and ${m.inputs} inputs. It relies most on ${top}.`;
    $('model-card').append(p);
  }).catch(() => { $('model-card').textContent = ''; });

  updateHints(); updateSnapshot();
})();
