# Development structural evidence

This exploratory screen maps experimentally observed kinase domains.
Its two eligible cases are insufficient to validate general biological
faithfulness. No test records are involved. All mapping files, local
identifiers, model weights and per-case attribution arrays remain private.

## Reference panel and rules

Use the three pinned [RCSB PDB](https://www.rcsb.org/) structures below.
Use chain A, the specified bound component and a maximum crystallographic
resolution of 2.60 Å. These entries report no mutations. Exclude alternate
assay identifiers even when the full amino-acid string is identical.
Require exact full InChIKey, the canonical target identifier and exact
full UniProt sequence. There is no salt stripping, analogue substitution
or approximate sequence matching. Require at least 80% observed C-alpha
coverage in the DBREF interval and exact agreement at all observed positions.
Use every passing development pair. Report domain evidence separately from
full-length structure matches. Check all matching folds independently.

| Source | Canonical reference | Chain and ligand | Resolution | Outcome |
|---|---|---|---:|---|
| [1M17](https://www.rcsb.org/structure/1M17) | [P00533](https://www.uniprot.org/uniprotkb/P00533/entry) | A, AQ4 999 | 2.60 Å | One eligible DAVIS development pair |
| [1XKK](https://www.rcsb.org/structure/1XKK) | [P00533](https://www.uniprot.org/uniprotkb/P00533/entry) | A, FMM 91 | 2.40 Å | One eligible DAVIS development pair |
| [2HYY](https://www.rcsb.org/structure/2HYY) | [P00519](https://www.uniprot.org/uniprotkb/P00519/entry) | A, STI 600 | 2.40 Å | No joint sequence and ligand match |

All three references lacked an exact KIBA development pair. A separate
exploratory KIBA check of the public ligand keys and target accessions for
[2ITY](https://www.rcsb.org/structure/2ITY), [4AG8](https://www.rcsb.org/structure/4AG8),
[4ASD](https://www.rcsb.org/structure/4ASD), [1A9U](https://www.rcsb.org/structure/1A9U),
[4AGD](https://www.rcsb.org/structure/4AGD), [3LCK](https://www.rcsb.org/structure/3LCK)
and [2GQG](https://www.rcsb.org/structure/2GQG) also yielded zero exact
joint matches. This second check was a feasibility screen only. It does
not expand the primary panel. Wider reference coverage or an instructor-
reviewed revision remains necessary before making biological claims.

## Contact mapping before attribution

Run [PLIP 3.0.0](https://doi.org/10.1093/nar/gkaf361) on public coordinates
only, using default interaction detection. These contacts are inferred from
experimental coordinates. They do not establish causal effects. Include
direct and water-mediated interactions, retaining the interaction type.
Map PDB heavy-atom serials by element and CONECT adjacency after the full
ligand identity check. Resolve equivalent mappings with the lexicographically
smallest tuple of input atom indices in PDB order. Report the number of
possible assignments. The DBREF offsets to UniProt are +24 for 1M17 and
zero for 1XKK. Check the residue symbol for every mapped contact.

| Structure | Observed domain | Mappings | PLIP interactions | Distinct ligand atoms | Distinct residues |
|---|---:|---:|---:|---:|---:|
| 1M17 | 95.12% | 1 | 8 | 5 | 7 |
| 1XKK | 88.11% | 2 | 13 | 15 | 12 |

1M17 had six hydrophobic interactions, one hydrogen bond and one water
bridge. 1XKK had eight hydrophobic interactions, one hydrogen bond, one
water bridge, one pi stack and two halogen bonds. The two mappings of
1XKK limit atom-level interpretation. These counts measure structural
coverage only. Model overlap requires the correct held-out checkpoints.

For each eligible pair evaluate all three models and all three seeds
using the checkpoint whose validation fold contains the pair. Use absolute
Integrated Gradients, the top fifth of ligand atoms rounded up and the top
ten visible residues, with stable index ordering for ties. Report overlap,
precision, recall, expected hits under uniform sampling and enrichment.
Count truncated contacts in the recall denominator. A zero visible-contact
expectation leaves enrichment undefined. Do not treat repeated seeds as
independent structures or infer a population confidence interval from two
structures of a single target. Neither a high overlap nor a convincing
heatmap establishes cause. Obtain independent mapping review.

## Local reproduction

Use the private local environment from the [training guide](TRAINING_EXECUTION_GUIDE.md).
Store public coordinates from `https://files.rcsb.org/download/ID.pdb`
and FASTA from `https://rest.uniprot.org/uniprotkb/ACCESSION.fasta` in
`artifacts/reference-structures`. Use uppercase identifiers. The pinned
SHA-256 hashes and reference metadata are in `scripts/structural_screen.py`.
Preserve those exact files as upstream archives can change.

~~~powershell
$src = (Resolve-Path 'artifacts/reference-structures').Path
$image = 'pharmai/plip@sha256:86d91bc80a424ce3832bfc92e37b546eeda0e7dd795710a90a15c399f4498e49'
foreach ($id in '1M17','1XKK','2HYY') {
  $out = (New-Item -ItemType Directory -Path "$src/$id" -ErrorAction Stop).FullName
  docker run --rm --network none --cpus 1 --memory 1g --cap-drop ALL --security-opt no-new-privileges --mount "type=bind,source=$src,target=/inputs,readonly" --mount "type=bind,source=$out,target=/out" $image -f "/inputs/$id.pdb" -x -o /out
}
.venv\Scripts\python.exe scripts/structural_validation.py --output artifacts/mapping-repeat
~~~

After all 90 fits verify, run the following once in a fresh local output
directory. Keep contact maps and per-case scores out of Git.

~~~powershell
.venv\Scripts\python.exe scripts/structural_validation.py --study artifacts/cv90-v1 --output artifacts/cv90-contacts-v1
~~~
