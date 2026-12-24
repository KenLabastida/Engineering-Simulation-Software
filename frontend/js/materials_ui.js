export class MaterialsUI {
  constructor(onMaterialSaved, onMaterialDeleted) {
    this.materials = [];
    this.editingKey = null;
    this.onSaved = onMaterialSaved;
    this.onDeleted = onMaterialDeleted;
    this._bindForm();
  }

  setMaterials(list) {
    this.materials = list || [];
    this.populateSelects();
  }

  get(key) {
    return this.materials.find((m) => m.key === key) || this.materials[1] || {
      key: "concrete", name: "Concrete", category: "Masonry", behavior: "solid",
      k: 1.4, u_val: 2.4, absorb: 0.65, transmit: 0, rho: 2400, cp: 880, roughness_mm: 1.5, youngs_gpa: 30, hex: "#858f9c", desc: "",
    };
  }

  populateSelects() {
    const ids = ["pe-mat", "ap-mat", "rp-mat"];
    for (const id of ids) {
      const sel = document.getElementById(id);
      if (!sel) continue;
      const prev = sel.value;
      sel.innerHTML = "";
      for (const m of this.materials) {
        if (m.key === "air") continue;
        if (id === "rp-mat" && !["steel_pipe", "copper", "pvc", "cast_iron", "aluminum", "brass"].includes(m.key) && m.builtin) {
          continue;
        }
        const opt = document.createElement("option");
        opt.value = m.key;
        opt.textContent = id === "rp-mat"
          ? `${m.name} (E=${m.youngs_gpa} GPa, ε=${m.roughness_mm} mm)`
          : `${m.name} [k=${m.k}, α=${Number(m.absorb).toFixed(2)}]`;
        sel.appendChild(opt);
      }
      if (prev && Array.from(sel.options).some((o) => o.value === prev)) {
        sel.value = prev;
      }
    }
  }

  renderCard(matKey, part = null, simPartResult = null) {
    const m = this.get(matKey);
    document.getElementById("mc-swatch").style.background = m.hex;
    document.getElementById("mc-name").textContent = m.name;
    document.getElementById("mc-cat").textContent = m.edited ? `${m.category} (Edited)` : (m.builtin ? m.category : `${m.category} (Custom)`);
    document.getElementById("mc-desc").textContent = m.desc || "";
    const items = [
      `k: ${m.k} W/m·K`,
      `U: ${m.u_val} W/m²·K`,
      `α: ${Number(m.absorb).toFixed(2)} solar`,
      m.behavior === "glazing" ? `τ: ${Number(m.transmit).toFixed(2)} trans.` : `E: ${m.youngs_gpa} GPa`,
      `ρ: ${m.rho} kg/m³`,
      `c_p: ${m.cp} J/kg·K`,
      `ε: ${m.roughness_mm} mm`,
      part ? `Vol: ${Number(part.volume_m3).toFixed(3)} m³` : "",
    ];
    if (simPartResult) {
      items.push(`T_pk: ${simPartResult.t_peak_c.toFixed(1)} °C`);
      items.push(`P_avg: ${simPartResult.p_avg_pa.toFixed(1)} Pa`);
    }
    document.getElementById("mc-grid").innerHTML = items.filter(Boolean).map((s) => `<span>${s}</span>`).join("");
  }

  openForm(mode, currentKey) {
    const form = document.getElementById("mat-form");
    const delBtn = document.getElementById("btn-mf-delete");
    if (mode === "edit" && currentKey) {
      const m = this.get(currentKey);
      this.editingKey = m.key;
      document.getElementById("mf-title").textContent = `Edit Material: ${m.name}`;
      document.getElementById("mf-name").value = m.name;
      document.getElementById("mf-cat").value = m.category;
      document.getElementById("mf-behavior").value = m.behavior === "fluid" ? "solid" : m.behavior;
      document.getElementById("mf-k").value = m.k;
      document.getElementById("mf-u").value = m.u_val;
      document.getElementById("mf-alpha").value = m.absorb;
      document.getElementById("mf-tau").value = m.transmit;
      document.getElementById("mf-rho").value = m.rho;
      document.getElementById("mf-cp").value = m.cp;
      document.getElementById("mf-rough").value = m.roughness_mm;
      document.getElementById("mf-e").value = m.youngs_gpa;
      document.getElementById("mf-color").value = m.hex;
      delBtn.classList.toggle("hidden", m.builtin && !m.edited);
      delBtn.textContent = m.builtin ? "Reset Default" : "Delete Custom";
    } else {
      this.editingKey = null;
      document.getElementById("mf-title").textContent = "Create Custom Material";
      document.getElementById("mf-name").value = "";
      document.getElementById("mf-cat").value = "Custom";
      document.getElementById("mf-behavior").value = "solid";
      document.getElementById("mf-k").value = "0.25";
      document.getElementById("mf-u").value = "1.20";
      document.getElementById("mf-alpha").value = "0.55";
      document.getElementById("mf-tau").value = "0.00";
      document.getElementById("mf-rho").value = "950";
      document.getElementById("mf-cp").value = "1200";
      document.getElementById("mf-rough").value = "0.10";
      document.getElementById("mf-e").value = "15";
      document.getElementById("mf-color").value = "#b87333";
      delBtn.classList.add("hidden");
    }
    form.classList.remove("hidden");
  }

  _bindForm() {
    document.getElementById("btn-mf-close").addEventListener("click", () => {
      document.getElementById("mat-form").classList.add("hidden");
    });

    document.getElementById("btn-mf-save").addEventListener("click", async () => {
      const payload = {
        key: this.editingKey || undefined,
        name: document.getElementById("mf-name").value.trim() || "Custom Material",
        category: document.getElementById("mf-cat").value.trim() || "Custom",
        behavior: document.getElementById("mf-behavior").value,
        k: parseFloat(document.getElementById("mf-k").value) || 0.5,
        u_val: parseFloat(document.getElementById("mf-u").value) || 1.4,
        absorb: parseFloat(document.getElementById("mf-alpha").value) || 0.55,
        transmit: parseFloat(document.getElementById("mf-tau").value) || 0.0,
        rho: parseFloat(document.getElementById("mf-rho").value) || 1200,
        cp: parseFloat(document.getElementById("mf-cp").value) || 900,
        roughness_mm: parseFloat(document.getElementById("mf-rough").value) || 0.1,
        youngs_gpa: parseFloat(document.getElementById("mf-e").value) || 20,
        hex: document.getElementById("mf-color").value || "#b87333",
      };
      const res = await fetch("/api/materials", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) return;
      const data = await res.json();
      this.setMaterials(data.materials);
      document.getElementById("mat-form").classList.add("hidden");
      if (this.onSaved) this.onSaved(data.material);
    });

    document.getElementById("btn-mf-delete").addEventListener("click", async () => {
      if (!this.editingKey) return;
      const res = await fetch(`/api/materials/${encodeURIComponent(this.editingKey)}`, { method: "DELETE" });
      if (!res.ok) return;
      const data = await res.json();
      this.setMaterials(data.materials);
      document.getElementById("mat-form").classList.add("hidden");
      if (this.onDeleted) this.onDeleted();
    });
  }
}
