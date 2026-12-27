/**
 * Deterministic MEDICO-DRUG safety engine.
 * Uses verified generic ingredients, brand aliases common in India, curated interaction rules,
 * duplicate therapy checks, and allergy cross-reactivity rules.
 * Never prescribes medicines or replaces qualified clinical pharmacology review.
 */

export interface DrugEntry {
  generic: string;
  drugClass: string;
  domain: 'modern_medicine' | 'ayurveda';
  indianBrands: string[];
  aliases: string[];
  allergyGroups: string[];
  sourceRef: string;
}

export interface InteractionRule {
  a: string;
  b: string;
  severity: 'critical' | 'major' | 'moderate';
  mechanism: string;
  clinicalAlert: string;
  sourceRef: string;
}

export interface DrugCheckAlert {
  type: 'duplicate_therapy' | 'interaction' | 'allergy_alert' | 'herb_drug_interaction';
  severity: 'critical' | 'major' | 'moderate';
  drugsInvolved: string[];
  title: string;
  details: string;
  sourceRef: string;
}

export interface DrugCheckResult {
  identifiedDrugs: {
    inputTerm: string;
    generic: string;
    drugClass: string;
    domain: 'modern_medicine' | 'ayurveda';
    sourceRef: string;
  }[];
  unrecognizedTerms: string[];
  alerts: DrugCheckAlert[];
  deterministicNotice: string;
}

export const DRUG_DATABASE: DrugEntry[] = [
  {
    generic: 'paracetamol',
    drugClass: 'Analgesic / Antipyretic',
    domain: 'modern_medicine',
    indianBrands: ['crocin', 'dolo', 'dolo-650', 'dolo 650', 'calpol', 'pacimol', 'sumo l'],
    aliases: ['acetaminophen', 'pcm'],
    allergyGroups: ['paracetamol'],
    sourceRef: 'National Formulary of India (NFI) 6th Ed.',
  },
  {
    generic: 'ibuprofen',
    drugClass: 'NSAID',
    domain: 'modern_medicine',
    indianBrands: ['brufen', 'combiflam', 'ibugesic'],
    aliases: ['nsaid'],
    allergyGroups: ['nsaid', 'ibuprofen'],
    sourceRef: 'WHO Model List of Essential Medicines / NFI 6th Ed.',
  },
  {
    generic: 'aspirin',
    drugClass: 'Antiplatelet / Salicylate NSAID',
    domain: 'modern_medicine',
    indianBrands: ['ecosprin', 'disprin', 'loprin'],
    aliases: ['acetylsalicylic acid', 'asa'],
    allergyGroups: ['salicylate', 'nsaid', 'aspirin'],
    sourceRef: 'NFI 6th Ed. / Indian Pharmacopoeia',
  },
  {
    generic: 'warfarin',
    drugClass: 'Vitamin K Antagonist Anticoagulant',
    domain: 'modern_medicine',
    indianBrands: ['warf', 'acitrom-class-note', 'uniwarfin'],
    aliases: ['coumarin'],
    allergyGroups: ['warfarin'],
    sourceRef: 'DailyMed / NFI Anticoagulant Monograph',
  },
  {
    generic: 'metformin',
    drugClass: 'Biguanide Antidiabetic',
    domain: 'modern_medicine',
    indianBrands: ['glycomet', 'glucophage', 'obimet'],
    aliases: [],
    allergyGroups: ['biguanide', 'metformin'],
    sourceRef: 'ICMR Guidelines for Type 2 Diabetes / NFI',
  },
  {
    generic: 'atorvastatin',
    drugClass: 'HMG-CoA Reductase Inhibitor (Statin)',
    domain: 'modern_medicine',
    indianBrands: ['atorva', 'lipitor', 'tonact', 'storvas'],
    aliases: [],
    allergyGroups: ['statin', 'atorvastatin'],
    sourceRef: 'NFI 6th Ed. Cardiovascular Section',
  },
  {
    generic: 'amlodipine',
    drugClass: 'Calcium Channel Blocker',
    domain: 'modern_medicine',
    indianBrands: ['amlong', 'stamlo', 'amlokind'],
    aliases: [],
    allergyGroups: ['amlodipine'],
    sourceRef: 'Standard Treatment Guidelines India (MoHFW)',
  },
  {
    generic: 'telmisartan',
    drugClass: 'Angiotensin II Receptor Blocker (ARB)',
    domain: 'modern_medicine',
    indianBrands: ['telma', 'telsartan', 'cresar'],
    aliases: [],
    allergyGroups: ['arb', 'telmisartan'],
    sourceRef: 'MoHFW Hypertension STG / NFI',
  },
  {
    generic: 'ramipril',
    drugClass: 'ACE Inhibitor',
    domain: 'modern_medicine',
    indianBrands: ['cardace', 'ramistar'],
    aliases: [],
    allergyGroups: ['ace_inhibitor', 'ramipril'],
    sourceRef: 'NFI 6th Ed.',
  },
  {
    generic: 'amoxicillin',
    drugClass: 'Beta-Lactam Antibiotic (Penicillin)',
    domain: 'modern_medicine',
    indianBrands: ['mox', 'augmentin', 'novamox'],
    aliases: ['amoxycillin', 'amox-clav'],
    allergyGroups: ['penicillin', 'beta_lactam', 'amoxicillin'],
    sourceRef: 'ICMR Antimicrobial Stewardship Guidelines',
  },
  {
    generic: 'azithromycin',
    drugClass: 'Macrolide Antibiotic',
    domain: 'modern_medicine',
    indianBrands: ['azee', 'azithral', 'zithromax'],
    aliases: [],
    allergyGroups: ['macrolide', 'azithromycin'],
    sourceRef: 'NFI 6th Ed.',
  },
  {
    generic: 'furosemide',
    drugClass: 'Loop Diuretic',
    domain: 'modern_medicine',
    indianBrands: ['lasix', 'frusenex'],
    aliases: ['frusemide'],
    allergyGroups: ['sulfonamide_diuretic', 'furosemide'],
    sourceRef: 'NFI 6th Ed.',
  },
  {
    generic: 'omeprazole',
    drugClass: 'Proton Pump Inhibitor',
    domain: 'modern_medicine',
    indianBrands: ['omez', 'ocid'],
    aliases: [],
    allergyGroups: ['ppi', 'omeprazole'],
    sourceRef: 'NFI 6th Ed.',
  },
  {
    generic: 'clopidogrel',
    drugClass: 'P2Y12 Antiplatelet',
    domain: 'modern_medicine',
    indianBrands: ['clopilet', 'plavix', 'deplatt'],
    aliases: [],
    allergyGroups: ['clopidogrel'],
    sourceRef: 'NFI 6th Ed.',
  },
  {
    generic: 'ashwagandha',
    drugClass: 'Ayurvedic Adaptogen (Withania somnifera)',
    domain: 'ayurveda',
    indianBrands: ['ashwagandha churna', 'ashwagandharishta'],
    aliases: ['withania somnifera', 'अश्वगंधा'],
    allergyGroups: ['ashwagandha'],
    sourceRef: 'Ayurvedic Pharmacopoeia of India (API) Part I, Vol I',
  },
  {
    generic: 'turmeric_curcumin',
    drugClass: 'Ayurvedic Anti-inflammatory (Curcuma longa)',
    domain: 'ayurveda',
    indianBrands: ['haldi', 'haridra khanda', 'curcumin'],
    aliases: ['turmeric', 'curcumin', 'haridra', 'हल्दी'],
    allergyGroups: ['turmeric'],
    sourceRef: 'API / NCCIH Herb-Drug Interaction Summary',
  },
  {
    generic: 'guggulu',
    drugClass: 'Ayurvedic Resin (Commiphora mukul)',
    domain: 'ayurveda',
    indianBrands: ['yogaraj guggulu', 'kanchanar guggulu', 'guggul'],
    aliases: ['guggul', 'commiphora mukul'],
    allergyGroups: ['guggulu'],
    sourceRef: 'Ayurvedic Pharmacopoeia of India / PubMed Clinical Reviews',
  },
];

export const INTERACTION_RULES: InteractionRule[] = [
  {
    a: 'warfarin',
    b: 'ibuprofen',
    severity: 'critical',
    mechanism: 'Additive bleeding risk and GI mucosal injury plus INR elevation.',
    clinicalAlert: 'Concurrent Warfarin and NSAID use markedly raises major gastrointestinal bleeding risk. Clinician review required.',
    sourceRef: 'FDA Drug Safety / NFI Anticoagulant Interaction Table',
  },
  {
    a: 'warfarin',
    b: 'aspirin',
    severity: 'critical',
    mechanism: 'Dual anticoagulant + antiplatelet hemostatic suppression.',
    clinicalAlert: 'Increased risk of severe hemorrhage; verify explicit cardiologist/hematologist indication and INR monitoring.',
    sourceRef: 'ACC/AHA & NFI Interaction Monograph',
  },
  {
    a: 'warfarin',
    b: 'ashwagandha',
    severity: 'moderate',
    mechanism: 'Potential additive pharmacodynamic or CYP-mediated anticoagulant modulation reported in herbal interaction literature.',
    clinicalAlert: 'Advise clinician awareness and closer INR surveillance if herbal supplements containing Withania somnifera are co-administered.',
    sourceRef: 'PubMed Herb-Drug Interaction Compendium / AYUSH Advisory Note',
  },
  {
    a: 'warfarin',
    b: 'turmeric_curcumin',
    severity: 'major',
    mechanism: 'Curcumin exhibits antiplatelet activity that can potentiate Warfarin bleeding tendency.',
    clinicalAlert: 'Supplemental high-dose curcumin/haridra extracts may elevate bleeding risk with Warfarin. Verify dose and INR.',
    sourceRef: 'NCCIH Clinical Digest & Natural Medicines Database Summary',
  },
  {
    a: 'aspirin',
    b: 'ibuprofen',
    severity: 'major',
    mechanism: 'Competitive COX-1 binding can blunt cardioprotective Aspirin effect and increase GI toxicity.',
    clinicalAlert: 'Ibuprofen may reduce low-dose aspirin antiplatelet efficacy and increase ulcer/bleeding risk.',
    sourceRef: 'FDA Ibuprofen-Aspirin Guidance',
  },
  {
    a: 'omeprazole',
    b: 'clopidogrel',
    severity: 'major',
    mechanism: 'CYP2C19 inhibition reduces conversion of clopidogrel to its active metabolite.',
    clinicalAlert: 'Avoid combining omeprazole with clopidogrel when an alternative PPI with lower CYP2C19 inhibition is appropriate (clinician decision).',
    sourceRef: 'FDA / EMA Clopidogrel Interaction Labeling',
  },
  {
    a: 'ramipril',
    b: 'ibuprofen',
    severity: 'major',
    mechanism: 'NSAIDs constrict afferent renal arterioles, reducing ACE-inhibitor antihypertensive effect and raising AKI risk.',
    clinicalAlert: 'Increased risk of acute kidney injury and hyperkalemia ("double/triple whammy" if combined with diuretic).',
    sourceRef: 'KDIGO AKI Clinical Practice Guideline',
  },
  {
    a: 'telmisartan',
    b: 'ibuprofen',
    severity: 'major',
    mechanism: 'ARB + NSAID combination reduces glomerular filtration pressure and blunts blood pressure control.',
    clinicalAlert: 'Monitor renal function, serum potassium, and blood pressure closely; consult prescribing clinician.',
    sourceRef: 'KDIGO / Standard Treatment Guidelines India',
  },
  {
    a: 'furosemide',
    b: 'ibuprofen',
    severity: 'moderate',
    mechanism: 'Prostaglandin inhibition diminishes natriuretic effect of loop diuretics.',
    clinicalAlert: 'May reduce diuretic effectiveness and elevate nephrotoxicity risk, especially with ACEi/ARB.',
    sourceRef: 'NFI 6th Ed.',
  },
  {
    a: 'atorvastatin',
    b: 'guggulu',
    severity: 'moderate',
    mechanism: 'Commiphora mukul can alter lipid metabolism and hepatic enzyme handling.',
    clinicalAlert: 'Limited clinical trial data on co-administration; monitor lipid profile and LFTs under physician supervision.',
    sourceRef: 'PubMed Clinical Review (Ayurvedic Herb-Drug Interactions)',
  },
  {
    a: 'paracetamol',
    b: 'warfarin',
    severity: 'moderate',
    mechanism: 'Prolonged high-dose paracetamol (>2 g/day for multiple days) may modestly elevate INR.',
    clinicalAlert: 'Monitor INR during multi-day therapeutic paracetamol dosing.',
    sourceRef: 'NFI / DailyMed Warfarin Monograph',
  },
];

function normalizeTerm(term: string): string {
  return term.toLowerCase().replace(/[^a-z0-9\u0900-\u097F\s-]/g, ' ').replace(/\s+/g, ' ').trim();
}

export function matchDrugEntry(rawTerm: string): DrugEntry | null {
  const norm = normalizeTerm(rawTerm);
  if (!norm) return null;

  for (const entry of DRUG_DATABASE) {
    if (norm.includes(entry.generic.replace(/_/g, ' ')) || norm === entry.generic) return entry;
    for (const alias of entry.aliases) {
      if (norm.includes(alias)) return entry;
    }
    for (const brand of entry.indianBrands) {
      if (norm.includes(brand)) return entry;
    }
  }
  // Special handling for brand "combiflam" containing both paracetamol + ibuprofen handled in multi-match helper
  return null;
}

function matchAllEntriesForTerm(rawTerm: string): DrugEntry[] {
  const norm = normalizeTerm(rawTerm);
  if (!norm) return [];
  // Combination Indian brand expansion: Combiflam = Ibuprofen + Paracetamol
  if (norm.includes('combiflam')) {
    return DRUG_DATABASE.filter((d) => d.generic === 'paracetamol' || d.generic === 'ibuprofen');
  }
  const single = matchDrugEntry(rawTerm);
  return single ? [single] : [];
}

export function runDeterministicDrugCheck(
  medicationList: string[],
  allergies: string[] = []
): DrugCheckResult {
  const identifiedDrugs: DrugCheckResult['identifiedDrugs'] = [];
  const unrecognizedTerms: string[] = [];
  const alerts: DrugCheckAlert[] = [];

  for (const raw of medicationList) {
    const cleaned = raw.trim();
    if (!cleaned) continue;
    const matches = matchAllEntriesForTerm(cleaned);
    if (matches.length === 0) {
      unrecognizedTerms.push(cleaned);
      continue;
    }
    for (const m of matches) {
      identifiedDrugs.push({
        inputTerm: cleaned,
        generic: m.generic,
        drugClass: m.drugClass,
        domain: m.domain,
        sourceRef: m.sourceRef,
      });
    }
  }

  // 1. Duplicate ingredient therapy detection
  const byGeneric = new Map<string, string[]>();
  for (const item of identifiedDrugs) {
    const arr = byGeneric.get(item.generic) ?? [];
    arr.push(item.inputTerm);
    byGeneric.set(item.generic, arr);
  }
  for (const [generic, terms] of byGeneric.entries()) {
    if (terms.length > 1) {
      const dbEntry = DRUG_DATABASE.find((d) => d.generic === generic);
      alerts.push({
        type: 'duplicate_therapy',
        severity: generic === 'paracetamol' || generic === 'warfarin' ? 'critical' : 'major',
        drugsInvolved: terms,
        title: `Duplicate Active Ingredient: ${generic}`,
        details: `Multiple entries map to ${generic} (${terms.join(', ')}). Risk of unintentional overdose or cumulative toxicity.`,
        sourceRef: dbEntry?.sourceRef ?? 'MEDICO-DRUG Deterministic Ingredient Registry',
      });
    }
  }

  // 2. Pairwise interaction rules (including herb-drug separation)
  const uniqueGenerics = Array.from(byGeneric.keys());
  for (let i = 0; i < uniqueGenerics.length; i++) {
    for (let j = i + 1; j < uniqueGenerics.length; j++) {
      const ga = uniqueGenerics[i];
      const gb = uniqueGenerics[j];
      const rule = INTERACTION_RULES.find(
        (r) => (r.a === ga && r.b === gb) || (r.a === gb && r.b === ga)
      );
      if (rule) {
        const entryA = DRUG_DATABASE.find((d) => d.generic === ga);
        const entryB = DRUG_DATABASE.find((d) => d.generic === gb);
        const isHerbDrug = entryA?.domain === 'ayurveda' || entryB?.domain === 'ayurveda';
        alerts.push({
          type: isHerbDrug ? 'herb_drug_interaction' : 'interaction',
          severity: rule.severity,
          drugsInvolved: [ga, gb],
          title: `${isHerbDrug ? 'Herb-Drug' : 'Drug-Drug'} Interaction: ${ga} + ${gb}`,
          details: `${rule.mechanism} ${rule.clinicalAlert}`,
          sourceRef: rule.sourceRef,
        });
      }
    }
  }

  // 3. Allergy cross-reactivity rules
  const normalizedAllergies = allergies.map((a) => normalizeTerm(a)).filter(Boolean);
  for (const allergy of normalizedAllergies) {
    for (const item of identifiedDrugs) {
      const entry = DRUG_DATABASE.find((d) => d.generic === item.generic);
      if (!entry) continue;
      const hit = entry.allergyGroups.some(
        (grp) => allergy.includes(grp.replace('_', ' ')) || allergy.includes(grp)
      );
      if (hit) {
        alerts.push({
          type: 'allergy_alert',
          severity: 'critical',
          drugsInvolved: [item.inputTerm],
          title: `Documented Allergy Match: ${allergy} → ${item.generic}`,
          details: `Patient allergy "${allergy}" matches pharmacological group for ${item.generic} (${item.drugClass}). Verify immediately with prescribing clinician.`,
          sourceRef: entry.sourceRef,
        });
      }
    }
  }

  // Sort alerts by severity
  const sevOrder = { critical: 0, major: 1, moderate: 2 };
  alerts.sort((x, y) => sevOrder[x.severity] - sevOrder[y.severity]);

  return {
    identifiedDrugs,
    unrecognizedTerms,
    alerts,
    deterministicNotice:
      'Rule-based lookup against curated reference entries. Decision-support signal only — never replaces a qualified physician or clinical pharmacist.',
  };
}
