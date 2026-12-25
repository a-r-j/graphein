### 1.7.9 - UNRELEASED

#### New Features

* Add `graphein.protein.tensor.dssp`: optimised NumPy and PyTorch implementations of [PyDSSP](https://github.com/ShintaroMinami/PyDSSP) (`assign_dssp`, `get_hbond_map`, `assign_dssp_np`, `get_hbond_map_np`) for tensor-based protein representations. Up to ~10x (NumPy) and ~4x (PyTorch) faster than PyDSSP, with identical assignments. Also adds full 8-state DSSP (`assign_dssp8`, `assign_dssp8_np`; H, B, E, G, I, T, S, loop) matching mkdssp 4.6.1, and DSSP solvent accessibility (`accessibility`, `accessibility_np`) matching mkdssp 4.6.1. [#483](https://github.com/a-r-j/graphein/pull/483)
* DSSP node features (`secondary_structure`, `rsa`, `asa`, `phi`, `psi`, `dssp_df`) are now computed natively (`graphein.protein.features.nodes.dssp.compute_dssp_df`), so `mkdssp` is no longer required. Output columns are unchanged and values match mkdssp 4.6.1, except that polyproline (`P`) is reported as loop and, for atoms with alternate locations, only the highest-occupancy conformer is used. `DSSPConfig` is deprecated and ignored (passing one gives a `FutureWarning`). DSSP runs on the structure in file order, so residue numbering that doesn't increase along a chain (e.g. a T4 lysozyme insertion numbered 1001+) and chain order are handled as by mkdssp, and a change of chain ID is a chain break. `G.graph["dssp_df"]` is indexed by node ID and holds the residues that are graph nodes, matched by chain, residue number and insertion code, so nodes whose ID carries an alt_loc label (e.g. `A:SER:10:A`) get their features, and with `insertions=False` residue 52 no longer gets 52A's. Waters or ligands numbered like a protein residue are not merged into it, and hydrogens are ignored even when the element column is blank. H-bond candidates come from a KD-tree rather than an L x L distance matrix, so large assemblies don't run out of memory. This also fixes disulfide-bonded cysteines losing their DSSP features (mkdssp reports them as lowercase codes, which did not map to residue names), and PDB files whose headers mkdssp 4 rejects. Modified residues peptide-bonded into a chain (e.g. `MSE`) now keep their own name in the `aa` column rather than their parent's (`MET`); `rsa` still uses the parent's maximum accessibility. [#483](https://github.com/a-r-j/graphein/pull/483)
* Add `add_bond_type_one_hot` edge feature for molecules. Fixes [#430](https://github.com/a-r-j/graphein/issues/430)
* The `graphein` CLI could only build graphs from the `ProteinGraphConfig()` defaults (peptide bonds only) or a YAML config the user wrote themselves, because the package shipped no configs. Built-in configs can now be passed to `-c` by name and listed with `--list-configs`; any other value is read as a path to a YAML file, as before. Includes `ca_distance_10`, a C-alpha graph with peptide bonds and 10 Å distance-threshold edges (`graphein -c ca_distance_10 -p path/to/pdbs -o path/to/output`). Running without `-c` is unchanged. Fixes [#123](https://github.com/a-r-j/graphein/issues/123) [#521](https://github.com/a-r-j/graphein/pull/521)

#### Breaking Changes

* YAML configs (`parse_config` and `graphein -c path.yml`) could run arbitrary code: `!func:` imported any Python callable named in the file (e.g. `!func:os.system`), and the loader added graphein's tags to PyYAML's global `yaml.FullLoader`, so every `yaml.full_load` in the process accepted them. `!func:` now only accepts functions in `graphein`, and configs are read with `ConfigLoader`, a `yaml.SafeLoader` subclass, so other loaders are untouched and `!!python/...` tags are rejected. Configs that name your own functions with `!func:` now raise a `yaml.constructor.ConstructorError`; build those configs in Python instead. [#527](https://github.com/a-r-j/graphein/pull/527)
* `add_hydrogen_bond_interactions` no longer adds `hbond` edges between sulphur atoms (Cys `SG`, Met `SD`), which are weak hydrogen bond donors/acceptors at best, or involving atoms of non-amino acid residues, such as ligands kept with `keep_hets`. Edges are added between donor-acceptor pairs only, so many existing `hbond` edges change. With `alt_locs=False` (`"exclude"`), atoms with alternate locations are now left out on residue graphs too, as they are when building nodes, so a residue whose side chain has alternate locations no longer gets hydrogen bonds from those atoms. [#437](https://github.com/a-r-j/graphein/issues/437) [#458](https://github.com/a-r-j/graphein/pull/458)

#### Bugfixes

* Fix `add_pi_stacking_interactions` and `add_t_stacking` missing stacked rings and raising `IndexError` on atom graphs. A ring normal can point to either face of its ring, and the unsigned angles between normals were compared directly, so whether two stacked rings got an edge depended on atom order (e.g. parallel rings with opposite normals were 180° apart and rejected). Angles are now folded to [0°, 90°]. `add_t_stacking` required both ring normals to be within 45° of the centroid vector, which rules out T-shapes, where one normal is roughly perpendicular to it (e.g. 4hhb `A:PHE:33`-`A:PHE:43`). Both functions now use GetContacts' angle criteria: normals at most 30° apart (pi-stacking) or 60-90° apart (T-stacking), and *either* normal within 45° of the centroid vector, with the limits included (previously pairs exactly at 30°, 45°, 60° or 90° were rejected). `add_t_stacking` takes `centroid_distance` and has a docstring. Its centroid cutoff is now GetContacts' 5.0 Å instead of a hardcoded 7.0 Å, so looser T-shapes are left out by default (e.g. 4hhb `A:PHE:33`-`A:PHE:43`, 5.2 Å apart); pass `centroid_distance=7.0` for the old cutoff. Rings were grouped by `node_id`, which on atom graphs is one atom, so normals couldn't be computed. On atom graphs, each conformer of a residue now has a ring of its atoms with that alt_loc and those without one (as on residue graphs), and two stacked rings are joined by one edge between their representative atoms, as in GetContacts: `CE1` for PHE and TYR, `CD2` for TRP. Rings missing any ring atom (truncated side chains) are skipped rather than raising `IndexError` or, when the atom isn't one of the three used for the normal, being kept with an off-centre centroid, as are rings with a NaN or infinite coordinate (which could get false edges), rings with collinear normal atoms and pairs of rings with the same centroid, which have no angle. Centroid pairs come from a KD-tree. `add_aromatic_interactions` had the same atom-graph bug: each ring atom was its own ring, so ring atoms 4.5-7 Å apart got `aromatic` edges whatever their rings' centroids. It now uses the same rings and joins every ring atom of one ring to every ring atom of the other. `compute_ring_normal` took the normal atoms in file order, so its sign depended on atom order, and raised `IndexError` when one was missing. It now uses `RING_NORMAL_ATOMS` order and raises `ValueError`. Fixes [#517](https://github.com/a-r-j/graphein/issues/517) [#518](https://github.com/a-r-j/graphein/issues/518) [#531](https://github.com/a-r-j/graphein/pull/531)
* Fix `add_vdw_interactions` and `add_vdw_clashes` with `remove_intraresidue=True` removing edges between different residues of the same type on a chain (e.g. `A:LEU:5` and `A:LEU:30`) on residue graphs. They compared node IDs with their last field dropped, which for residue nodes is the residue number. Pairs of atoms in the same residue (chain, residue number and insertion code) are now left out before edges are added. [#513](https://github.com/a-r-j/graphein/pull/513)
* Fix interaction edge functions (`add_hydrophobic_interactions`, `add_disulfide_interactions`, `add_ionic_interactions`, `add_aromatic_interactions`, `add_aromatic_sulphur_interactions`, `add_cation_pi_interactions`, `add_vdw_interactions`/`add_vdw_clashes`, `add_pi_stacking_interactions`, `add_t_stacking`, `add_backbone_carbonyl_carbonyl_interactions`, `add_salt_bridges`) missing or misplacing edges around alt locs and insertions. They assigned atoms to nodes by `node_id`, but residue node IDs carry the CA's alt_loc (`A:LEU:5:A`), so a residue whose CA alone had an alt_loc lost its other atoms' edges; and with `insertions=False`, atoms of removed inserted residues (e.g. `52A`) gave their edges to the parent residue (`H:TYR:52`). The new `assign_atoms_to_nodes` matches atoms to nodes by chain, residue name and number and insertion code (and atom name and alt_loc for atom graphs), and gives each alt-loc node (e.g. with `alt_locs="include"`) the atoms of its own conformer plus those without an alt_loc. `add_hydrogen_bond_interactions` uses it too: previously every conformer's atoms were given to every alt-loc node of a residue, and its peptide bond check could take C/N coordinates from a different conformer. `add_salt_bridges` could add edges to atoms not in the graph (e.g. of unselected chains), and `add_backbone_carbonyl_carbonyl_interactions` paired C and O of different conformers of the same residue. With `alt_locs="include"`, none of these functions add edges between a residue's conformer nodes any more (e.g. `A:PHE:33:A` and `A:PHE:33:B`): they are alternatives, but shared atoms or rings 4.5-7 Å apart gave them hydrophobic, vdW, aromatic or pi-stacking edges. A residue node whose CA has no alt_loc now gets one conformer of the rest of its residue in every function, chosen by `alt_locs` from all of the residue's atoms. Previously it was chosen separately from each function's subset of atoms (e.g. only the side chain), so per-atom occupancies could give one residue different conformers in different edge types; with `"include"` it got every conformer, so e.g. its aromatic ring centroid sat between the two rings. Fixes [#509](https://github.com/a-r-j/graphein/issues/509) [#513](https://github.com/a-r-j/graphein/pull/513)
* Fix `NON_STANDARD_RESIS_PARENT` mapping `DTR` (D-tryptophan) to itself rather than `TRP`, and add the Amber/CHARMM protonation state names (`HSD`/`HSE`/`HSP`, `HID`/`HIE`/`HIP`, `ASH`, `GLH`, `LYN`) and `DAS`. `HBOND_RESIDUE_VARIANTS` is now derived from it, excluding `MODIFIED_SIDE_CHAIN_RESIS`. [#509](https://github.com/a-r-j/graphein/issues/509) [#513](https://github.com/a-r-j/graphein/pull/513)
* `get_contacts_df` with no `contacts_dir` set ran GetContacts into the shared `/tmp`, at a predictable name another user could plant a symlink at, never deleted the file (its clean-up compared the `Path` to the string `"/tmp/"`, which is never equal), and set `config.contacts_dir` to `/tmp` for every later call. It now uses a private temporary directory that is removed afterwards, and leaves the config unchanged. Likewise, `get_obj_file` and `create_mesh` with a `pdb_code` and no `out_dir` saved `<pdb_code>.obj` in `/tmp`; they now save it in a new private temporary directory. [#530](https://github.com/a-r-j/graphein/pull/530)
* `PDBManager` downloads the CATH domain list over HTTPS from `download.cathdb.info` rather than over FTP, so it can't be tampered with in transit. [#530](https://github.com/a-r-j/graphein/pull/530)
* External tools were run through a shell with paths pasted into the command string, so a path with a space broke the command and a path containing shell syntax (e.g. `;`) ran extra commands. `esmfold_fasta`, `esm_embed_fasta`, `foldcompress_database`, `run_get_contacts` and `graphein.ml.clustering.blast` now pass arguments as lists, and `create_pairs_for_clustering` deletes BLAST databases with `Path.unlink` rather than `rm -f`. Also fixes `esmfold_fasta(cpu_only=True, cpu_offload=True)` passing `--cpu-only--cpu-offload` as one flag. [#527](https://github.com/a-r-j/graphein/pull/527)
* `graphein.ml.clustering.blast` wrote its query and results to fixed names in `/tmp` (`sequence_temp<pid>.txt`, `blast<pid>.txt`), so threads in one process overwrote each other's files and, on a shared machine, another user could plant a symlink there. It now uses a private `tempfile.TemporaryDirectory` inside `tmp_folder`. [#527](https://github.com/a-r-j/graphein/pull/527)
* `get_smiles_from_zinc` and `get_zinc_id_from_smile` turned off TLS certificate verification for the whole Python process, and never turned it back on, after any `URLError`, then retried. Errors are now raised. The RegNetwork downloaders likewise turned it off while downloading (for every thread); they now verify certificates. [#527](https://github.com/a-r-j/graphein/pull/527)
* Download the bpRNA databases and `PDBManager`'s SIFTS CATH/UniProt and EC number maps over HTTPS again, so they can't be tampered with in transit. EBI's HTTPS service is back (see [#514](https://github.com/a-r-j/graphein/pull/514)). [#527](https://github.com/a-r-j/graphein/pull/527)
* `get_chembl_id_from_smiles`, `get_chembl_metadata` and `add_chembl_metadata` returned the wrong molecule for SMILES containing `#`: bioservices put the SMILES in the URL path unencoded, so `#` started a URL fragment and, e.g., `C#N` (hydrogen cyanide) was looked up as `C` (methane, CHEMBL17564). Queries are now URL-encoded. [#528](https://github.com/a-r-j/graphein/pull/528)
* Mesh creation no longer hangs forever if PyMOL fails to start, stops responding or doesn't write the `.obj` file. `ProteinMeshConfig.max_wait_seconds` (default `600`, `None` to wait indefinitely) limits each step: PyMOL starting, each call to it, and writing the `.obj` file. On a timeout `create_mesh` raises `TimeoutError` and stops the hung PyMOL, so the next call starts a fresh one; it raises `RuntimeError` if PyMOL exits. The limit applies only while `create_mesh` runs, so a PyMOL session you started yourself keeps its own (no) timeout. Also, `create_mesh` waits for the `.obj` file to finish writing before reading it, and saves it to an absolute path, so `os.chdir` no longer makes it wait in the wrong directory. The `.obj` path for a structure file replaces its whole extension (`model.mmtf` gave `model.mobj`), and `out_dir` no longer needs a trailing slash (`out_dir="meshes"` gave `meshes3eiy.obj`). Fixes [#431](https://github.com/a-r-j/graphein/issues/431) [#449](https://github.com/a-r-j/graphein/pull/449)
* Fix `construct_graph` with `insertions=False` dropping residues that have an insertion after them (e.g. both H 52 and 52A of an antibody). `remove_alt_locs` sorted the dataframe by occupancy but never restored the original order (it checked `keep` after overwriting it), so `remove_insertions` could keep 52A's atoms as the "first" of each residue number and then drop them as insertions. `remove_alt_locs` now restores the order and keeps the first conformer in file order on occupancy ties. [#483](https://github.com/a-r-j/graphein/pull/483)
* `read_pdb_to_dataframe` returns mmCIF and MMTF atoms in file order. biopandas splits `ATOM` and `HETATM` records, which were joined with every `HETATM` after the `ATOM`s, so modified residues such as `MSE` were moved out of their chain. [#483](https://github.com/a-r-j/graphein/pull/483)
* Fix `PDBManager` failing to initialise with `URLError: <urlopen error [Errno 111] Connection refused>`, which also broke the `creating_datasets_from_the_pdb` notebook. EBI's `ftp.ebi.ac.uk` refuses or times out HTTPS connections, so the SIFTS CATH/UniProt and EC number maps could not be downloaded. They are now fetched over HTTP, which EBI still serves (the CATH domain list already used FTP). [#514](https://github.com/a-r-j/graphein/pull/514)
* Fix `alt_locs` handling (`remove_alt_locs`, used by `construct_graph` with the default `alt_locs="max_occupancy"`) building residues from atoms of different conformers. The alternate location was chosen per atom, so a residue mixed conformers when occupancies are refined per atom (e.g. 3NIR A7, where only `CA` favours conformer B) or when the conformers are different residues (microheterogeneity, e.g. 3NIR A22, where Pro's `CG` and `CD` were kept alongside Ser's `OG`). One conformer is now kept per residue: the one with the highest (or lowest) mean occupancy, ties going to the first in the file, or the first / last conformer. A conformer modelled with fewer atoms (e.g. 2VB1 Tyr20 B, built up to `CG`) is kept as deposited. `"exclude"` now drops every atom with an `alt_loc`, as documented, including atoms found in only one conformer. [#515](https://github.com/a-r-j/graphein/pull/515)
* Fix `ProteinGraphDataset` and `InMemoryProteinGraphDataset` failing with `'NoneType' object has no attribute 'nodes'` when any structure (e.g. a PDB that failed to download or parse) gave no graph: `construct_graphs_mp` returns `None` for failed graphs, which were passed to graph transformations and the PyG converter. Failed structures are now left out of the dataset with a warning. `ProteinGraphDataset` keeps each graph with its example index, so labels and file names no longer shift onto other structures after a failure or a `pre_filter` rejection (previously the wrong graph was saved under a structure's name, or saving raised an `IndexError`). It records left-out examples in `processed/failed_examples.txt` (exposed as `failed_examples`), so reloading doesn't reprocess the dataset. Also fixes `ProteinGraphDataset.get` with `chain_selections`, which looked for a file name containing whitespace, and `len(InMemoryProteinGraphDataset)` counting input structures rather than stored graphs. Fixes [#345](https://github.com/a-r-j/graphein/issues/345), [#409](https://github.com/a-r-j/graphein/issues/409) [#511](https://github.com/a-r-j/graphein/pull/511)
* Fix `graphein.ml.datasets.foldcomp_dataset` failing to import without the optional `lightning` package (`NameError: name 'L' is not defined`), which also made `FoldCompDataset` unusable. Only `FoldCompLightningDataModule` needs `lightning`; it now raises an `ImportError` with install instructions when created without it.
* Fix `granularity="centroids"` (and `"rna_centroid"`) giving most residues of multi-chain structures another residue's centroid (up to ~70 Å off). `convert_structure_to_centroids` assigned centroids to CA rows by row order, but `calculate_centroid_positions` sorts residues by residue number before chain. Centroids are now matched to residues by chain, residue number, residue name and insertion code. Reported in [#423](https://github.com/a-r-j/graphein/pull/423).
* `PDBManager` no longer writes the PDB → CC ligand map to its CC → PDB map file before overwriting it, which left the wrong map in place (and never regenerated it) if interrupted between the two writes. `generate_pdb_ligand_mappings` and `process_chem_comp_results_and_write_to_file` accept `pdb_to_cc_output_file=None` to skip that file. `generate_pdb_ligand_mappings` raises a `ValueError` listing the allowed values for invalid `chem_comp_types`, rather than a `KeyError`. From [#445](https://github.com/a-r-j/graphein/pull/445).
* Fix `add_k_nn_edges`, `add_distance_threshold` and `add_distance_window` treating residues that share a residue number but differ in insertion code (e.g. 52 and 52A) as 0 apart in sequence, so kNN edges between them were never added. Fix `add_sequence_distance_edges` / `add_peptide_bonds` and `peptide_bonds` not bonding them (e.g. 52-52A). Sequence separation now comes from the new `graphein.protein.utils.sequence_positions`, which counts inserted residues as positions of their own (so 100 and 101 are 7 apart with 100A-100F between them) and keeps gaps in numbering. Fixes [#410](https://github.com/a-r-j/graphein/issues/410) [#457](https://github.com/a-r-j/graphein/pull/457)
* Fix `GraphFormatConvertor` (nx → pyg) misaligning edge features with `edge_index` on undirected graphs: `to_undirected` doubled and reordered the edges but not `kind` (left with one entry per undirected edge, in the original order). All edge features, tensor or not, now follow the symmetrized `edge_index`. `edge_index_<kind>` names now use the sorted kinds, so they no longer depend on set iteration order. Self-loop features are no longer summed, and edges without a `kind` no longer raise. Node and edge features missing on some nodes / edges no longer misalign or raise; numeric ones are `NaN` there (also for DGL). Graph-level attributes no longer replace node or edge features of the same name. Parallel edges in multigraphs are kept. No longer needs `to_undirected(..., reduce=...)`. Fix `convert_nx_to_pyg_data` flattening edge feature values (and failing on numeric ones). Fixes [#392](https://github.com/a-r-j/graphein/issues/392), [#217](https://github.com/a-r-j/graphein/issues/217)
* Fix `save_graph_to_pdb`, `save_pdb_df_to_pdb` and `save_rgroup_df_to_pdb` dropping atom charges. `cpdb` returns charges as written in the PDB (`"2+"`, `"1-"`), which `pd.to_numeric(..., errors="coerce")` turned into `NaN`. Charges are now written in PDB format (`2+`, `1-` in columns 79-80) rather than biopandas' float format. `save_graph_to_pdb` and `save_rgroup_df_to_pdb` now call `save_pdb_df_to_pdb`. Adds `pdb_charge_to_numeric`.
* Fix `add_peptide_bonds` / `add_sequence_distance_edges` and `peptide_bonds` overwriting the kinds of existing edges (they checked `G.has_edge` with loop positions instead of node IDs). [#461](https://github.com/a-r-j/graphein/pull/461)
* Fix `compute_chain_graph` and `compute_secondary_structure_graph` with `return_weighted_graph=True` adding edge kinds to the input graph (edge kind sets were shared rather than copied). [#461](https://github.com/a-r-j/graphein/pull/461)
* Fix the sdist (and the wheel `uv build` builds from it) containing no Python code: the hatch sdist `include` list only listed the README, LICENSE and two CSVs. It now includes `graphein/`. Removes the unused `MANIFEST.in`, which hatchling ignores.
* Fix `graphein.protein.tensor.to_dataframe` (and `to_pdb`) raising `ValueError: All arrays must be of the same length` for any `fill_value` other than `1e-5`: atoms were selected with `fill_value` but their coordinates with the default. Both now come from one `get_full_atom_coords(x, fill_value)` call. [#510](https://github.com/a-r-j/graphein/pull/510)
* Fix `sidechain_torsion` raising `KeyError: 'SE'` for selenocysteine in 38-atom tensors (the layout it checks for to keep SEC's chi angle). Chi atom indices now come from `ATOM_NUMBERING_MODIFIED`, which includes `SE`. [#510](https://github.com/a-r-j/graphein/pull/510)
* Fix `sidechain_torsion` returning fewer rows than residues when the structure ends in residues without chi angles other than ALA, GLY, UNK or SEC (e.g. PYL or a non-standard residue): rows stopped at the last residue with chi angles. It now always returns one (masked) row per residue. [#510](https://github.com/a-r-j/graphein/pull/510)
* Replace deprecated class-based `Config` with `model_config = ConfigDict(...)` in `GRNGraphConfig` and `PPIGraphConfig` to silence `PydanticDeprecatedSince20` warnings.
* Fix `add_hydrogen_bond_interactions` finding few or no hydrogen bonds. It paired any of a list of truncated atom names (e.g. `ND`, `OE`) that rarely matched real atom names, and searched `rgroup_df`, which has no backbone atoms. Edges now require a donor-acceptor pair (using `HYDROGEN_BOND_DONORS`/`HYDROGEN_BOND_ACCEPTORS`, and backbone `N`/`O`) in different residues (backbone `N` of proline variants, hydroxyprolines and N-methylated residues such as `MLE` is not a donor), ignoring pairs that covalent geometry alone puts within range across a peptide bond (backbone `N`-`O`, and Ser `OG` / Thr `OG1`(i)-`N`(i+1)). D-amino acids and Amber/CHARMM protonation states (e.g. `DSN`, `HIE`, `HSD`, `ASH`; `HBOND_RESIDUE_VARIANTS`) use their parent residue's side chain donors/acceptors; modified side chains such as phosphorylated `SEP` do not. Atoms are assigned to nodes by chain, residue name and number and insertion code (a custom `rgroup_df`'s `node_id` column is ignored, and a warning is logged if no atoms match), so residues whose CA has an alt_loc keep their other atoms, and with `insertions=False` removed inserted residues no longer add edges to their parent residue. Adds `distance_threshold` and `hbond_types` (backbone-backbone, backbone-side chain, side chain-side chain) arguments. `rgroup_df` now defaults to `G.graph["raw_pdb_df"]`, as backbone hydrogen bonds need backbone atoms, and a warning is logged if backbone types are requested from a dataframe without them (e.g. `G.graph["rgroup_df"]`). Pairs are found with a KD-tree rather than a full distance matrix, so large structures no longer need O(N²) memory. Fixes [#437](https://github.com/a-r-j/graphein/issues/437) [#458](https://github.com/a-r-j/graphein/pull/458)
* Fix `construct_graph` raising `KeyError` (in `three_to_one_with_mods`) on structures prepared for molecular dynamics, which name residues by protonation state: CHARMM `HSD`/`HSE`/`HSP`, Amber `ASH`/`GLH`/`LYN`, and the D-aspartic acid code `DAS` were missing from `RESI_THREE_TO_1`. They now map to their parent residues' one-letter codes. [#458](https://github.com/a-r-j/graphein/pull/458)

#### Misc

* Install PyTorch in CI from wheels only (`--no-build`), pin `lightning` in the docs workflow, and in the Dockerfile install only wheels for pip packages, require hashes for the locked dependencies, pin `notebook`, and drop the unused `jupyter_contrib_nbextensions`. Exclude `notebooks/` and `datasets/` from SonarCloud analysis, as they are examples rather than library code. [#530](https://github.com/a-r-j/graphein/pull/530)
* Harden the GitHub Actions workflows. The docker test workflow uploaded coverage by piping `https://codecov.io/bash` into `bash` (the deprecated uploader that was compromised in 2021); it now uses `codecov/codecov-action` with OIDC, and coverage includes the notebook run. All workflows give `GITHUB_TOKEN` read-only `contents` (the release job also creates releases), pin every action to a commit SHA and don't leave credentials in the checkout. Releases are published to PyPI with Trusted Publishing instead of the `PYPI_API_TOKEN` secret, without the uv cache, and the archived `actions/create-release` and `actions/upload-release-asset` are replaced by `gh release create`, which also attaches the wheel. [#527](https://github.com/a-r-j/graphein/pull/527)
* Remove the `bioservices` dependency, which kept `setuptools` pinned below 81 (Dependabot alerts for GHSA-h35f-9h28-mq5c and GHSA-xmj3-9gf7-h52w): `bioservices<1.15` imports `pkg_resources`, removed in setuptools 81, and every later release (up to 1.16.0) requires `lxml<6`, which is affected by CVE-2026-41066 with no fixed 5.x release. graphein only used it for four REST calls, now made with `requests`: ChEMBL molecule lookups (`graphein.molecule.chembl`) and the HGNC/UniProt sequence lookups in `graphein.ppi` and `graphein.grn` `add_sequence_to_nodes` (shared as `graphein.ppi.features.node_features.add_uniprot_sequences`). UniProt sequences are fetched by accession rather than by a search for it. Errors from these services now raise `requests.HTTPError`. Drops 17 transitive packages, including `lxml`. `requests`, already imported by graphein, is now a declared dependency. The `extras` now require `propy3>=2`, which no longer imports `pkg_resources` (outputs are unchanged), and the lockfile has `setuptools` 84.2.1 and `mistune` 3.3.4 (CVE-2026-97698, CVE-2026-97699). [#528](https://github.com/a-r-j/graphein/pull/528)
* Remove the duplicate citation from the docs landing page. `index.rst` includes the README (which already has a "Citing Graphein" section with a highlighted BibTeX block) and then repeated the same citation in an unhighlighted `latex` block. The repeated block and its intro line are gone. [#507](https://github.com/a-r-j/graphein/pull/507)
* Build the docs with a GitHub Actions workflow (`.github/workflows/docs.yaml`) on every PR and deploy them to GitHub Pages on pushes to `master`, replacing manual pushes to the `gh-pages` branch (last updated in 2022). Notebooks are rendered from their saved outputs. Fixes the docs build with Sphinx 9 (`NewTypeDataDocumenter` removed, duplicate intersphinx URLs rejected) and `rdkit.Mol` annotations in `graphein.molecule.graphs` (now `Chem.Mol`), which broke `sphinx_codeautolink`.
* Remove `.gitattributes`, whose only rule (`export-subst` for versioneer's `graphein/_version.py`) targeted a file deleted in [#276](https://github.com/a-r-j/graphein/pull/276).
* Speed up `graphein.protein.tensor` helpers by replacing per-atom and per-residue tensor loops with single `.tolist()` calls and dict lookups: `to_dataframe` (~6x on 4hhb), `infer_residue_types` and `is_complete_structure` (~7x), `protein_df_to_tensor`, and the sidechain torsion atom indexing used by `sidechain_torsion`. Output is unchanged. Adds tests for `is_complete_structure` and `has_complete_residue`. [#472](https://github.com/a-r-j/graphein/pull/472)
* Find atom pairs with a KD-tree (`scipy.spatial.cKDTree.query_pairs`, via the new `get_interacting_atom_pairs`) instead of a dense O(N²) distance matrix in `add_hydrophobic_interactions`, `add_disulfide_interactions`, `add_ionic_interactions`, `add_aromatic_sulphur_interactions`, `add_cation_pi_interactions`, `add_vdw_interactions`/`add_vdw_clashes`, `add_backbone_carbonyl_carbonyl_interactions`, `add_salt_bridges`, `add_distance_threshold` and `add_distance_window`. On an atom graph of 4hhb (4,779 atoms) `add_vdw_interactions` goes from 0.31 s to 0.06 s and `add_distance_threshold` from 0.22 s to 0.03 s, and large structures no longer need N² memory (~180 MB for 4hhb's atoms). Edges are unchanged, except that `add_distance_threshold` no longer gives every node a self-loop when `long_interaction_threshold <= 0`: the dense matrix counted each node's zero distance to itself. [#509](https://github.com/a-r-j/graphein/issues/509) [#516](https://github.com/a-r-j/graphein/pull/516)
* Speed up `graphein.protein.tensor.build_sidechain` ~12x (50 ms → 4 ms on 4hhb) by building all residues of a type together, one atom at a time, instead of one `sn_nerf` call per atom per residue. `sn_nerf` now accepts batched points. Output is unchanged up to float32 rounding (< 5e-5 Å). Single-residue inputs no longer raise `IndexError`. [#510](https://github.com/a-r-j/graphein/pull/510)
* Speed up `graphein.protein.tensor.sidechain_torsion` ~2.5x (0.71 → 0.31 ms on 4hhb with `embed=True`) by looking up each residue's chi atoms in a per-residue-type index table and computing all chi angles in one call, instead of a Python loop over residues followed by `to_dense_batch` and padding. Output is unchanged. [#510](https://github.com/a-r-j/graphein/pull/510)
* Tidy `graphein.protein.tensor`: `dihedrals_to_rad` / `torsion_to_rad` use one strided `atan2`; `idealize_backbone` builds its target tensors once instead of every step; `protein_df_to_chain_tensor` uses `pd.factorize` instead of a one-hot matrix and `argmax`; `kabsch` uses `torch.linalg.svd` instead of the deprecated `torch.svd`. `angles` no longer imports `einops`. Output is unchanged. [#510](https://github.com/a-r-j/graphein/pull/510)
* Allow NumPy 2 (`numpy<3`, was `numpy<2`). The `<2` pin blocked installing graphein next to packages that need NumPy 2; graphein no longer uses any API NumPy 2 removed. [#475](https://github.com/a-r-j/graphein/pull/475)
* Drop support for Python 3.10, which has reached end of life. Minimum supported version is now Python 3.11.
* Mechanical readability cleanups across `graphein` and `tests`: return values directly instead of assigning them first, `x in d` instead of `x in d.keys()`, `X | None` and builtin generics instead of `typing` aliases, `OSError` instead of `IOError`, `functools.cache`, f-strings instead of `%`-formatting, and comprehensions or `dict.update` instead of manual loops. Behaviour is unchanged. [#519](https://github.com/a-r-j/graphein/pull/519)
* Use `tqdm.auto` in `graphein.protein.tensor.dataset`, the remaining module still importing plain `tqdm`, so its progress bars render as widgets in Jupyter instead of printing a new line per update. [#422](https://github.com/a-r-j/graphein/pull/422)

### 1.7.8 - 24/01/2026

#### Breaking Changes

* Require Python >= 3.10 and pin `cpdb-protein==0.3.0` (which requires Python >= 3.10). Drop Python 3.8 and 3.9 from the CI matrices. [#460](https://github.com/a-r-j/graphein/pull/460)

#### New Features

* Add `num_heavy_atoms` molecule node feature to count non-hydrogen neighbours of each atom.

#### Breaking Changes

* Remove Jraph support from `graphein.ml.GraphFormatConvertor` (`"jraph"` is no longer a supported format). Jraph is no longer maintained, and `convert_nx_to_jraph` crashed on any graph with more than one node. [#462](https://github.com/a-r-j/graphein/pull/462)

#### Bugfixes

* Fix `GraphFormatConvertor` conversion to DGL: edge features were built from node features (so edges got node attributes, or the conversion failed), conversion with the default `verbose="gnn"` columns crashed because DGL rejects an empty feature dict, numeric edge features raised `TypeError`, and selecting the `distance` edge feature raised `KeyError`. Feature collection is also now linear in graph size. [#462](https://github.com/a-r-j/graphein/pull/462)
* Fix `import_message` calls that wrongly did (`biovec`) or did not (`rdkit` in `graphein.molecule.graphs`, `nest_asyncio`) suggest `pip install graphein[extras]`, and add a test checking every call against `.requirements/extras.in`. Fixes [#248](https://github.com/a-r-j/graphein/issues/248)
* Fix file-based molecular graph names for dotted filenames and Windows paths.
* Fix the README molecular graph example to initialize `MoleculeGraphConfig` and call `construct_graph`.
* Fix `NameError` in `graphein.molecule.atoms` when rdkit is not installed by guarding rdkit-dependent constants with `_HAS_RDKIT` flag
* Fix computation of `GetContacts` edges for local renamed structures [#436](https://github.com/a-r-j/graphein/pull/436). Fixes [#435](https://github.com/a-r-j/graphein/issues/435)
* Hotfix for incorrect dataframe indexing resulting in correct edge addition in `add_distance_threshold` [#419](https://github.com/a-r-j/graphein/pull/419)
* Fixes unnecessary download for pre-existing structure files retrieved from AlphaFold database in `graphein.ml.ProteinGraphDataset`[#426](https://github.com/a-r-j/graphein/pull/426)
* Fixes H coords are included when constructing molecule graph from SD file [#427](https://github.com/a-r-j/graphein/issues/427).
* Fix `add_aromatic_sulphur_interactions` and `add_cation_pi_interactions` never adding edges (they compared node IDs against residue names). Their tests now require at least one edge. [#460](https://github.com/a-r-j/graphein/pull/460)
* `add_distance_threshold` and `add_distance_window` now look up nodes in the filtered DataFrame the distance matrix was computed from, not `G.graph["pdb_df"]`. [#460](https://github.com/a-r-j/graphein/pull/460)
* Fix `PDBManager._frames_are_sequential` only checking the last pair of split time frames; it now checks that all frames are strictly increasing. [#460](https://github.com/a-r-j/graphein/pull/460)
* Fix `NameError` on importing `graphein.ml.metrics` (missing `Union` and `unbatch` imports in `gdt.py`). [#460](https://github.com/a-r-j/graphein/pull/460)
* Fix `NameError` in `graphein.molecule.utils.copy_edit_mol` (and so `get_clique_mol`), which called an undefined `copy_atom`. [#460](https://github.com/a-r-j/graphein/pull/460)
* Fix `graphein.ml.clustering.get_seq_records` with an `alphabet`: Biopython >= 1.78 rejects the `alphabet` argument and removed `_verify_alphabet`. `alphabet` is now a string of allowed letters, every sequence is checked (not only `*`-terminated ones), and the warning reports `record.id` instead of crashing on `record.seq.id`. [#460](https://github.com/a-r-j/graphein/pull/460)
* Fix the same-chain check in `graphein.rna.edges.atomic.add_atomic_edges`, which only rejected empty chain IDs and so allowed covalent edges between chains. Ports the protein fix from [#201](https://github.com/a-r-j/graphein/pull/201) ([#199](https://github.com/a-r-j/graphein/issues/199)). [#460](https://github.com/a-r-j/graphein/pull/460)
* Replace insecure `tempfile.mktemp` with `tempfile.mkstemp` in `graphein.utils.pymol.core` when exporting PyMOL session images.
* `construct_graph` (protein and molecule) and `ProteinGraphDataset` no longer mutate the config passed in, or share one default config between calls. [#470](https://github.com/a-r-j/graphein/pull/470)
* Fix `AttributeError` with `verbose=True` in protein, molecule, GRN and PPI graph construction (`nx.info` was removed in NetworkX 3). [#470](https://github.com/a-r-j/graphein/pull/470)
* `parse_pymol_commands` returns an empty list instead of `None` when the config has no commands. [#470](https://github.com/a-r-j/graphein/pull/470)
* `graphein.rna.graphs.construct_graph` raises a `ValueError` when given no input instead of returning `None`. [#470](https://github.com/a-r-j/graphein/pull/470)
* `compute_esm_embedding` rejects an invalid `representation` instead of silently returning `None`. [#470](https://github.com/a-r-j/graphein/pull/470)
* `blast` removes its temporary files when there are no hits, and uses per-process file names. [#470](https://github.com/a-r-j/graphein/pull/470)
* `graphein.protein.tensor` fixes [#474](https://github.com/a-r-j/graphein/pull/474):
  * `kabsch` no longer returns a reflection when `allow_reflections=False`. The residue-wise version now returns the optimal rotation, and no longer raises `NameError` with `allow_reflections=True`.
  * Replace `torch.cross` without `dim` with `torch.linalg.cross`. The old calls crossed along the first dimension of size 3, so dihedrals for a batch of 3 proteins (or a length-4 protein) and `place_o_coords` for 3-residue chains were wrong.
  * `idealize_backbone` now anchors to the input coordinates (the MSE term compared the coordinates with themselves), and `Protein.idealize_backbone` respects `cache`.
  * `build_sidechain` accepts sin/cos (8 column) torsions.
  * `plot_distance_matrix` works with `AtomTensor` inputs; `plot_structure` names traces by atom and no longer raises `IndexError` for non-default `atoms`.
  * `Protein.plot_dihedrals` uses cached dihedrals instead of crashing.
  * `protein_df_to_tensor` keeps the slot of residues with none of `atoms_to_keep` instead of shifting later residues, and respects `insertions` when numbering residues.
  * `dihedrals_to_coords` works without bond lengths (fixed geometry).
  * `sidechain_torsion` no longer crashes padding trailing ALA/GLY/UNK/SEC residues when no residue has four chi angles.
  * `get_backbone_bond_lengths` fills missing N-CA lengths with the N-CA bond length (1.458 Å) instead of the C-N one.
  * `get_full_atom_coords` no longer breaks when a single coordinate equals the fill value.
  * `ProteinDataset.get` raises `FileNotFoundError` for missing files instead of returning `None`, and `process` no longer prints file names.

#### Misc

* Speed up and simplify `graphein.protein.tensor`: dict lookups in `protein_df_to_tensor` and `residue_type_tensor`, cached sidechain build parameters, no GPU syncs for NaN checks, one `residue_ids` helper for residue IDs, one helper for PyG `keys`, and fixed docstring examples. [#474](https://github.com/a-r-j/graphein/pull/474)
* Lint with all pyflakes rules, remove unused imports and variables, replace mutable default arguments, drop the Python 2 pymol shim, replace `eval` dispatch in `GraphFormatConvertor` with `getattr`, and modernise type annotations (PEP 585/604). [#470](https://github.com/a-r-j/graphein/pull/470)
* Speed up edge construction and features [#460](https://github.com/a-r-j/graphein/pull/460):
  * Replace per-pair `.loc` lookups with arrays or dicts in the protein distance threshold, distance window, kNN, pi-stacking, T-stacking, aromatic-sulphur and cation-pi edges.
  * Use a set for the minimum-distance filter in `add_distance_window`.
  * Stop rebuilding `list(G.nodes())` per element in the molecule distance-threshold and kNN edges and in the protein 3D plots.
  * Use `itertuples` for GetContacts edges.
  * Use precomputed coordinate dicts in the geometry vector features.
  * Use `.astype(str)` when building node IDs.
  * Use column arrays in the protein and RNA covalent (`add_atomic_edges`) loops.
  * Use sets for membership checks in `extract_subgraph_from_node_list(inverse=True)` and `asteroid_plot`.
* Remove quadratic list-membership checks in `create_pairs_for_clustering`, `generate_random_sets` and `PDBManager` PDB download checks. [#460](https://github.com/a-r-j/graphein/pull/460)
* Close files opened in `blast` and `generate_random_sets`. [#460](https://github.com/a-r-j/graphein/pull/460)
* Replace `black`, `isort` and `flake8` with `ruff` (formatting, import sorting and linting) in CI, pre-commit and dev requirements, and consolidate the code style CI jobs into one. [#460](https://github.com/a-r-j/graphein/pull/460)
* Remove dead code (an overwritten unbatch result in `ProteinBatch`, unused locals in `GDT_TS`/`TMScore`) and tidy idioms across the codebase. [#460](https://github.com/a-r-j/graphein/pull/460)
* Switch to UV package management. ([#451](https://github.com/a-r-j/graphein/pull/451))
* Replace `tqdm` with `tqdm.auto`. ([#445](https://github.com/a-r-j/graphein/pull/445))
* Wrap JSON parsing in `StringIO` due to pandas deprecating string parsing. ([#445](https://github.com/a-r-j/graphein/pull/445))
* Bump `cpdb` version. ([#451](https://github.com/a-r-j/graphein/pull/451))
* Add `weights_only=False` to notebooks. ([#451](https://github.com/a-r-j/graphein/pull/451))

### 1.7.7 - 03/08/2024

#### Bugfixes

* Hotfix greater than/less than operations in PDBManager oligmer selection to include equality. [#408](https://github.com/a-r-j/graphein/pull/408).
* Fixes progress bar for `download_pdb_multiprocessing`. [#394](https://github.com/a-r-j/graphein/pull/394)
* Add support for DSSP >4. Backwards compatibility is still supported. [#355](https://github.com/a-r-j/graphein/pull/355). Fixes [#353](https://github.com/a-r-j/graphein/issues/353).
* Fixes bug where RSA features are missing from nodes with insertion codes. [#355](https://github.com/a-r-j/graphein/pull/355). Fixes [#354](https://github.com/a-r-j/graphein/issues/353).
* Fix bug where the `deprotonate` argument is not wired up to `graphein.protein.graphs.construct_graphs`. [#375](https://github.com/a-r-j/graphein/pull/375)
* Add missing modified residue `AYA` to constants [#390](https://github.com/a-r-j/graphein/pull/390)
* Fix bug where the `deprotonate` argument is not wired up to `graphein.protein.graphs.construct_graphs` [#375](https://github.com/a-r-j/graphein/pull/375)
* Fix cluster file loading bug in `pdb_data.py` [#396](https://github.com/a-r-j/graphein/pull/396)
* Uses [`cpdb`](https://github.com/a-r-j/CPDB) as default PDB file parser for improved performance. [#323](https://github.com/a-r-j/graphein/pull/323).
* Improves storage of hetatm data in `graphein.protein.tensor.io.protein_to_pyg` [#397](https://github.com/a-r-j/graphein/pull/397).

#### Misc

* set logging to false by default and added mmcif support [#402](https://github.com/a-r-j/graphein/pull/402)
* add metadata options for uniprot, ecnumber and CATH code to pdb manager [#398](https://github.com/a-r-j/graphein/pull/398)
* bumped logging level down from `INFO` to `DEBUG` at several places to reduced output length [#391](https://github.com/a-r-j/graphein/pull/391)
* exposed `fill_value` and `bfactor` option to `protein_to_pyg` function. [#385](https://github.com/a-r-j/graphein/pull/385) and [#388](https://github.com/a-r-j/graphein/pull/388)
* Updated Foldcomp datasets with improved setup function and updated database choices such as ESMAtlas. [#382](https://github.com/a-r-j/graphein/pull/382)
* Resolve issue with notebook version and `pluggy` in Dockerfile. [#372](https://github.com/a-r-j/graphein/pull/372)
* Remove `typing_extension` as dependency since we now primarily support Python >=3.8 and `Literal` is included in `typing` there.

### 1.7.6 - 08/02/2024

#### Bugfixes

* Fixes bug in pdb_manager for clustering sequences via mmseqs [#377](https://github.com/a-r-j/graphein/pull/377)
* Remove hydrogen isotopes as well in `graphein.protein.graphs.deprotonate_structure`. [#337](https://github.com/a-r-j/graphein/pull/337)
* Fixes bug in sidechain torsion angle computation for structures containing `PYL`/other non-standard amino acids ([#357](https://github.com/a-r-j/graphein/pull/357)). Fixes [#356](https://github.com/a-r-j/graphein/issues/356).
* Replaces RCSB PDB FTP urls with new API. [#364](https://github.com/a-r-j/graphein/pull/364)
* In Pandas `1.2.0` and later, The default value of regex for `Series.str.replace()` will change from `True` to `False`. So we need use regular expressions explicitly now, to suppress a FutureWarning. By @StevenAZy ([#359](https://www.github.com/a-r-j/graphein/pull/359))

### 1.7.5 - 27/10/2024

* Improves the tensor->PDB writer (`graphein.protein.tensor.io.to_pdb`) by automatically unravelling residue-level b-factor predictions/annotations ([#352](https://github.com/a-r-j/pull/352)).

### 1.7.4 - 26/10/2023

* Adds support for PyG 2.4+ ([#350](https://www.github.com/a-r-j/graphein/pull/339))
* Fixes `add_sequence_neighbour_vector` to have a zero vector when no neighbor is feasible. Extend to handle insertion codes ([#336](https://github.com/a-r-j/graphein/pull/336)).

### 1.7.3 - 30/08/2023

* Fixes edge case in FoldComp database download if target directory has same name as database ([#339](https://github.com/a-r-j/graphein/pull/339))

### 1.7.2 - 28/08/2023

* Pins BioPandas version to latest

### 1.7.1 - 26/07/2023

#### New Features

* [Feature] - [#305](https://github.com/a-r-j/graphein/pull/305) Adds the `add_virtual_beta_carbon_vector` function inspired by [RFdiffusion](https://github.com/RosettaCommons/RFdiffusion/blob/main/rfdiffusion/coords6d.py#L37) and ProteinMPNN.

#### API Changes

* Chain selections are now specified with either `"all"` or a list of strings (e.g. `["A", "B"]`) rather than a single selection string (e.g. `"AB"`). This is a necessary change due to MMTF support which can have multicharacter chain identifiers. [#307](https://github.com/a-r-j/graphein/pull/307)

#### Improvements

* [Bugfix] - [#305](https://github.com/a-r-j/graphein/pull/305) Fixes `add_k_nn_edges` for the case when some residues were dropped before (e.g. when some alt_locs are removed).
* [Bugfix] - [#305](https://github.com/a-r-j/graphein/pull/305) Removes obsolete `remove_insertions` in [`rgroup_df` construction](https://github.com/a-r-j/graphein/blob/649a490505740a266b26976807e7f303c2a32ff0/graphein/protein/graphs.py#L540).
* [Bugfix] - [#305](https://github.com/a-r-j/graphein/pull/305) Fixes the construction of geometric features when beta-carbons or side chains are missing in non-glycine residues (for example in `H:CYS:104` in 3SE8).
* [Bugfix] - [#305](https://github.com/a-r-j/graphein/pull/305) Fixes data types of geometric feature vectors: `object` -> `float`.
* [Bugfix] - [#301](https://github.com/a-r-j/graphein/pull/301) Fixes the conversion of undirected NetworkX graph to directed PyG data.
* [Bugfix] - [#334](https://github.com/a-r-j/graphein/pull/334) Fixes the corner case of the NetworkX -> PyG conversion when input graph has no edges.

<https://github.com/a-r-j/graphein/pull/334>

#### Bugfixes

* Adds missing `stage` parameter to `graphein.ml.datasets.foldcomp_data.FoldCompDataModule.setup()`. [#310](https://github.com/a-r-j/graphein/pull/310)
* Ensures exproting groups of PDB chains with PDBManager selects the first model for multu-model structures. [#311](https://github.com/a-r-j/graphein/pull/311)
* Fixes bug with exporting PDBs with only one splitting strategy in PDBManager [#311](https://github.com/a-r-j/graphein/pull/311)
* Fixes incorrect jaxtyping syntax for variable size dimensions [#312](https://github.com/a-r-j/graphein/pull/312)
* Fixes shape of angle embeddings for `graphein.protein.tesnor.angles.alpha/kappa`. [#315](https://github.com/a-r-j/graphein/pull/315)
* Fixes initialisation of `Protein` objects. [#317](https://github.com/a-r-j/graphein/issues/317) [#318](https://github.com/a-r-j/graphein/pull/318)
* Fixes incorrect `rad` and `embed` argument logic in `graphein.protein.tensor.angles.dihedrals/sidechain_torsion` [#321](https://github.com/a-r-j/graphein/pull/321)
* Fixes incorrect start padding in pNeRF output [#321](https://github.com/a-r-j/graphein/pull/321)
* Fixes `pyyaml` breaking installation [#328](https://github.com/a-r-j/graphein/pull/328)
* Fixes setting ID for PyG data objects when loading from a path to a `.pdb` file [#332](https://github.com/a-r-j/graphein/pull/332)

#### Other Changes

* Adds transform composition to FoldComp Dataset [#312](https://github.com/a-r-j/graphein/pull/312)
* Adds entry point for biopandas dataframes in `graphein.protein.tensor.io.protein_to_pyg`. [#310](https://github.com/a-r-j/graphein/pull/310)
* Adds support for `.ent` files to `graphein.protein.graphs.read_pdb_to_dataframe`. [#310](https://github.com/a-r-j/graphein/pull/310)
* Obsolete residues with no replacement are now returned by `graphein.protein.utils.get_obsolete_mapping`. [#310](https://github.com/a-r-j/graphein/pull/310)
* Adds the ability to store a dictionary of HETATM positions in `Data`/`Protein` objects created in the `graphein.protein.tensor` module. [#307](https://github.com/a-r-j/graphein/pull/307)
* Improved handling of non-standard residues in the `graphein.protein.tensor` module. [#307](https://github.com/a-r-j/graphein/pull/307)
* Insertions retained by default in the `graphein.protein.tensor` module. I.e. `insertions=True` is now the default behaviour.[#307](https://github.com/a-r-j/graphein/pull/307)
* `plot_pyg_data` now also plots some geometric features if present. [#305](https://github.com/a-r-j/graphein/pull/305)
* Adds transform composition to FoldComp Dataset [#312](https://github.com/a-r-j/graphein/pull/312)
* Improve FoldComp dataloading performance and include B factors (pLDDT) in output. [#313](https://github.com/a-r-j/graphein/pull/313) [#315](https://github.com/a-r-j/graphein/pull/315)
* Add new helper functions to PDBManager [#322](https://github.com/a-r-j/graphein/pull/322) (@amorehead)
* Add non-standard 'CYX' to `RESI_THREE_TO_1`.

### 1.7.0 - 10 /04/2023

#### New Features

* [PDBManager] - [#272](https://github.com/a-r-j/graphein/pull/272) Adds a utility for creating custom dataset splits from the PDB.
* [FoldComp Dataset] - [#284](https://github.com/a-r-j/graphein/pull/284) - Create ML datasets from FoldComp databases.
* [ESM] - [#284](https://github.com/a-r-j/graphein/pull/284) - Wrapper for ESMFold batch folding & embedding.
* [Downloads] MMTF downloading now supported in download utilities. [#272](https://github.com/a-r-j/graphein/pull/272)

#### API Changes

* The `pdb_path` argument to many functions (e.g. `graphein.protein.graphs.construct_graph`) has been renamed to `path` as this can now accept MMTF files in addition to PDB files.
* `Protein` tensors have coordinates renamed from `Protein.x` to `Protein.coords`. [#272](https://github.com/a-r-j/graphein/pull/272)

#### Other changes

* Tensor types are now defined using [`jaxtyping`](https://github.com/google/jaxtyping), removing the `torchtyping` dependency [#272](https://github.com/a-r-j/graphein/pull/272)
* Drops explicit Python 3.7 support. Colab now runs on 3.8+. [#272](https://github.com/a-r-j/graphein/pull/272)
* Dockerfile now builds from `pytorch/pytorch:1.13.0-cuda11.6-cudnn8-runtime` (replaces `pytorch/pytorch:1.9.1-cuda11.1-cudnn8-runtime`) [#272](https://github.com/a-r-j/graphein/pull/272)
* Missing `os` import fixed in [#297(https://github.com/a-r-j/graphein/pull/297). Fixes [#296](https://github.com/a-r-j/graphein/issues/296)

### 1.6.0 - 18/03/2023

#### New Features

* [Metrics] - [#245](https://github.com/a-r-j/graphein/pull/221) Adds a selection of structural metrics relevant to protein structures.
* [Tensor Operations] - [#244](https://github.com/a-r-j/graphein/pull/244) Adds suite of utilities for working directly with tensor-based representations of proteins (graphein.protein.tensor).
* [Tensor Operations] - [#244](https://github.com/a-r-j/graphein/pull/244) Adds suite of utilities for working with ESMfold (graphein.protein.folding_utils).

#### Improvements

* [Feature] = [#277](https://github.com/a-r-j/graphein/pull/227) Adds support for pathlib paths for protein graph creation. [#269](https://github.com/a-r-j/graphein/issues/269)
* [Logging] - [#221](https://github.com/a-r-j/graphein/pull/221) Adds global control of logging with `graphein.verbose(enabled=False)`.
* [Logging] - [#242](https://github.com/a-r-j/graphein/pull/242) Adds control of protein graph construction logging. Resolves [#238](https://github.com/a-r-j/graphein/issues/238)

#### Protein

* [Bugfix] - [#222]<https://github.com/a-r-j/graphein/pull/222)> Fixes entrypoint for user-defined `df_processing_funcs` ([#216](https://github.com/a-r-j/graphein/issues/216))
* [Feature] = [#263](https://github.com/a-r-j/graphein/pull/263) Adds control of Alt Loc selection strategy. N.b. Default `ProteinGraphConfig` changed to include insertions by default (`insertions=True`) and `alt_locs="max_occupancy"`.
* [Feature] - [#264](https://github.com/a-r-j/graphein/pull/264) Adds entrypoint to `graphein.protein.graphs.construct_graph` for passing in a BioPandas dataframe directly.
* [Feature] - [#229](https://github.com/a-r-j/graphein/pull/220) Adds support for filtering KNN edges based on self-loops and chain membership. Contribution by @anton-bushuiev.
* [Feature] - [#234](https://github.com/a-r-j/graphein/pull/234) Adds support for aggregating node features over residues (`graphein.protein.features.sequence.utils.aggregate_feature_over_residues`).
* [Bugfix] - [#234](https://github.com/a-r-j/graphein/pull/234) fixes use of nullcontext in silent graph construction.
* [Bugfix] - [#234](https://github.com/a-r-j/graphein/pull/234) Fixes division by zero errors for edge colouring in visualisation.
* [Bugfix] - [#254](https://github.com/a-r-j/graphein/pull/254) Fix peptide bond addition for all atom graphs.
* [Bugfix] - [#223](https://github.com/a-r-j/graphein/pull/220) Fix handling of insertions in protein graphs. Insertions are now given IDs like: `A:SER:12:A`. Contribution by @manonreau.
* [Bugfix] - [#226](https://github.com/a-r-j/graphein/pull/226) Catches failed AF2 structure downloads [#225](https://github.com/a-r-j/graphein/issues/225)

* [Bugfix] - [#229](https://github.com/a-r-j/graphein/pull/220) Fixes bug in KNN edge computation. Contribution by @anton-bushuiev.
* [Bugfix] - [#220](https://github.com/a-r-j/graphein/pull/220) Fixes edge metadata conversion to PyG. Contribution by @manonreau.
* [Bugfix] - [#220](https://github.com/a-r-j/graphein/pull/220) Fixes centroid atom grouping & avoids unnecessary edge computation where none are found. Contribution by @manonreau.

* [Bugfix] - [#268](https://github.com/a-r-j/graphein/pull/268) Fixes 'sequence' metadata feature for atomistic graphs, removing duplicate residues. Contribution by @kamurani.

#### ML

* [Bugfix] - [#234](https://github.com/a-r-j/graphein/pull/234) - Fixes bugs and improves `conversion.convert_nx_to_pyg` and `visualisation.plot_pyg_data`. Removes distance matrix (`dist_mat`) from defualt set of features converted to tensor.

#### Utils

* [Improvement] - [#234](https://github.com/a-r-j/graphein/pull/234) - Adds `parse_aggregation_type` to retrieve aggregation functions.

#### RNA

* [Bugfix] - [#281](https://github.com/a-r-j/graphein/pull/234) - Bugfix for nx->PyG conversion for graphs containing edges without "kind" attributes. Contribution by @rg314.

#### Constants

* [Improvement] - [#234](https://github.com/a-r-j/graphein/pull/234) - Adds 1 to 3 mappings to `graphein.protein.resi_atoms`.

#### Documentation

* [Tensor Module] - [#244](https://github.com/a-r-j/graphein/pull/244) Documents new graphein.protein.tensor module.
* [CI] - [#244](https://github.com/a-r-j/graphein/pull/244) Updates to intersphinx maps

#### Package

* [CI] - [#244](https://github.com/a-r-j/graphein/pull/244) CI now runs for python 3.8, 3.9 and torch 1.12.0 and 1.13.0
* [CI] - [#244](https://github.com/a-r-j/graphein/pull/244) Separate builds for core library and library with DL dependencies.
* [Licence] - [#244](https://github.com/a-r-j/graphein/pull/244) Bump to 2023

### 1.5.2 - 19/9/2022

#### Protein

* [Bugfix] - [#206](https://github.com/a-r-j/graphein/pull/206) Fixes `KeyError` when using `graphein.protein.edges.distance.node_coords`
* [Bugfix] - Includes missing data files in `MANIFEST.in` #205

#### GRN

* [Bugfix] - [#208](https://github.com/a-r-j/graphein/pull/208) - Resolves SSL issues with RegNetwork.

#### ML

* [Feature] - [#208](https://github.com/a-r-j/graphein/pull/208) support for loading local pdb files by `ProteinGraphDataset` and `InMemoryProteinGraphDataset`.

> by adding a params:`pdb_paths` and set the `self.raw_dir` to the root path(`self.pdb_path`) of pdb_paths list (the root path should be only one, pdb files should be under the same folder).
>
> it allows loading pdb files from the `self.pdb_path` instead of loading from `self.raw`.
> If you wish to download from af2 or pdb, just set `pdb_paths` to `None` and it goes back to the former version.

#### CI

* [Bugfix] - [#208](https://github.com/a-r-j/graphein/pull/208) explicitly installs `jupyter_contrib_nbextensions` in Docker.

### 1.5.1

#### Protein

* [Feature] - [#186](https://github.com/a-r-j/graphein/pull/186) adds support for scaling node sizes in plots by a computed feature. Contribution by @cimranm
* [Feature] - [#189](https://github.com/a-r-j/graphein/pull/189/) adds support for parallelised download from the PDB.
* [Feature] - [#189](https://github.com/a-r-j/graphein/pull/189/) adds support for: van der waals interactions, vdw clashes, pi-stacking interactions, t_stacking interactions, backbone carbonyl-carbonyl interactions, salt bridges
* [Feature] - [#189](https://github.com/a-r-j/graphein/pull/189/) adds a `residue_id` column to PDB dfs to enable easier accounting in atom graphs.
* [Feature] - [#189](https://github.com/a-r-j/graphein/pull/189/) refactors torch geometric datasets to use parallelised download for faster dataset preparation.

#### Bugfixes

* [Patch] - [#187](https://github.com/a-r-j/graphein/pull/187) updates sequence retrieval due to UniProt API changes.
* [Patch] - [#189](https://github.com/a-r-j/graphein/pull/189) fixes bug where chains and PDB identifiers were not properly aligned in `ml.ProteinGraphDataset`.
* [Patch] - [#201](https://github.com/a-r-j/graphein/pull/201) Adds missing `MSE` to `graphein.protein.resi_atoms.RESI_NAMES`, `graphein.protein.resi_atoms.RESI_THREE_TO_1`. [#200](https://github.com/a-r-j/graphein/issues/200)
* [Patch] - [#201](https://github.com/a-r-j/graphein/pull/201) Fixes bug where check for same-chain always evaluates as False. [#199](https://github.com/a-r-j/graphein/issues/199)
* [Patch] - [#201](https://github.com/a-r-j/graphein/pull/201) Fixes bug where deprotonation would only remove hydrogens based on `atom_name` rather than `element_symbol`. [#198](https://github.com/a-r-j/graphein/issues/198)
* [Patch] - [#201](https://github.com/a-r-j/graphein/pull/201) Fixes bug in ProteinGraphDataset input validation.

#### Breaking Changes

* [#189](https://github.com/a-r-j/graphein/pull/189/) refactors PDB download util. Now returns path to download file, does not accept a config object but instead receives the output directory path directly.

### 1.5.0

#### Protein

* [Feature] - #165 adds support for direct AF2 graph construction.
* [Feature] - #165 adds support for selecting model indices from PDB files.
* [Feature] - #165 adds support for extracting interface subgraphs from complexes.
* [Feature] - #165 adds support for computing the radius of gyration of a structure.
* [Feature] - #165 adds support for adding distances to protein edges.
* [Feature] - #165 adds support for fully connected edges in protein graphs.
* [Feature] - #165 adds support for distance window-based edges for protein graphs.
* [Feature] - #165 adds support for transformer-like positional encoding of protein sequences.
* [Feature] - #165 adds support for plddt-like colouring of AF2 graphs
* [Feature] - #165 adds support for plotting PyG Data object (e.g. for logging to WandB).
* [Feature] - [#170](https://github.com/a-r-j/graphein/pull/170) Adds support for viewing edges in `graphein.protein.visualisation.asteroid_plot`. Contribution by @avivko.
* [Patch] - [#178](https://github.com/a-r-j/graphein/pull/178) Fixes [#171](https://github.com/a-r-j/graphein/pull/171) and optimizes `graphein.protein.features.nodes.dssp`. Contribution by @avivko.
* [Patch] - [#174](https://github.com/a-r-j/graphein/pull/174) prevents insertions always being removed. Resolves [#173](https://github.com/a-r-j/graphein/issues/173). Contribution by @OliverT1.
* [Patch] - #165 Refactors HETATM selections.

#### Molecules

* [Feature] - #165 adds additional graph-level molecule features.
* [Feature] - #165 adds support for generating conformers (and 3D graphs) from SMILES inputs
* [Feature] - #163 Adds support for molecule graph generation from an RDKit.Chem.Mol input.
* [Feature] - #163 Adds support for multiprocess molecule graph construction.

#### RNA

* [Feature] - #165 adds support for 3D RNA graph construction.
* [Feature] - #165 adds support for generating RNA SS from sequence using the Nussinov Algorithm.

#### Changes

* [Patch] - #163 uses tqdm.contrib.process_map insteap of multiprocessing.Pool.map to provide progress bars in multiprocessing.
* [Fix] - #165 makes returned subgraphs editable objects rather than views
* [Fix] - #165 fixes global logging set to "debug".
* [Fix] - #165 uses rich progress for protein graph construction.
* [Fix] - #165 sets saner default for node size in 3d plotly plots
* [Dependency] - #165 Changes CLI to use rich-click instead of click for prettier formatting.
* [Package] - #165 Adds support for logging with loguru and rich
* [Package] - Pin BioPandas version to 0.4.1 to support additional parsing features.

#### Breaking Changes

* #165 adds RNA SS edges into graphein.protein.edges.base_pairing
* #163 changes separate filetype input paths to `graphein.molecule.graphs.construct_graph`. Interface is simplified to simply `path="some/path.extension"` instead of separate inputs like `mol2_path=...` and `sdf_path=...`.

### 1.4.0 - UNRELEASED

* [Patch] - #158 changes the eigenvector computation method from `nx.eigenvector_centrality` to `nx.eigenvector_centrality_numpy`.
* [Feature] - #154 adds a way of checking that DSSP is executable before trying to use it. #154
* [Feature] - #157 adds support for small molecule graphs using RDKit. Resolves #155.
* [Feature] - #159 adds support for conversion to Jraph graphs for JAX users.

#### Breaking Changes

* #157 refactors config matching operators from `graphein.protein.config` to `graphein.utils.config`
* #157 refactors config parsing operators from `graphein.utils.config` to `graphein.utils.config_parser`

### 1.3.0 - 5/4/22

* [Feature] - #141 adds edge construction based on sequence distance.
* [Feature] - #143 adds equality and isomorphism testing functions between graphs, nodes and edges ([#142](https://github.com/a-r-j/graphein/issues/142))
* [Feature] - #144 adds support for chain-level and secondary structure-level graphs with associated visualisation tools and tutorial. Resolves [#128](https://github.com/a-r-j/graphein/issues/128)
* [Feature] - #144 adds support for chord diagram visualisations.
* [Feature] - #144 adds support for automagically downloading new PDB files for obsolete structures.
* [Feature] - #150 adds support for hydrogen bond donor and acceptor counts node features. #145
* [Misc] - #144 makes visualisation functions accessible in the `graphein.protein` namespace. #138
* [Bugfix] - #147 fixes error in `add_distance_threshold` introduced in v1.2.1 that would prevent the edges being added to the graph. [#146](https://github.com/a-r-j/graphein/issues/146)
* [Bugfix] - #149 fixes a bug in `add_beta_carbon_vector` that would cause coordinates to be extracted for multiple positions if the residue has an altloc. Resolves [#148](https://github.com/a-r-j/graphein/issues/148)

### 1.2.1 - 16/3/22

* [Feature] - #124 adds support for vector features associated protein protein geometry. #120 #122
* [Feature] - #124 adds visualisation of vector features in 3D graph plots.
* [Feature] - #121 adds functions for saving graph data to PDB files.
* [Bugfix] - #136 changes generator comprehension when updating coordinates in subgraphs to list comprehension to allow pickling
* [Bugfix] - #136 fixes bug in edge construction functions using chain selections where nodes from unselected chains would be added to the graph.

#### Breaking Changes

* #124 refactors `graphein.protein.graphs.compute_rgroup_dataframe` and moves it to `graphein.protein.utils`. All internal references have been moved accordingly.

### 1.2.0 - 4/3/2022

* [Feature] - #104 adds support for asteroid plots and distance matrix visualisation.
* [Feature] - #104 adds support for protein graph analytics (`graphein.protein.analysis`)
* [Feature] - #110 adds support for secondary structure & surface-based subgraphs
* [Feature] - #113 adds CLI support(!)
* [Feature] - #116 adds support for onehot-encoded amino acid features as node attributes.
* [Feature] - #119 Adds plotly-based visualisation for PPI Graphs
* [Bugfix] - #110 fixes minor bug in `asa` where it would fail if added as a first/only dssp feature.
* [Bugfix] - #110 Adds install for DSSP in Dockerfile
* [Bugfix] - #110 Adds conda install & DSSP to tests
* [Bugfix] - #119 Delaunay Triangulation computed over all atoms by default. Adds an option to restrict it to certain atom types.
* [Bugfix] - #119 Minor fixes to stability of RNA Graph Plotting
* [Bugfix] - #119 add tolerance parameter to add_atomic_edges
* [Documentation] - #104 Adds notebooks for visualisation, RNA SS Graphs, protein graph analytics
* [Documentation] - #119 Overhaul of docs & tutorial notebooks. Adds interactive plots to docs, improves docstrings, doc formatting, doc requirements.

#### Breaking Changes

* #119 - Refactor RNA Graph constants from graphein.rna.graphs to graphein.rna.constants. Only problematic if constants were accessed directly. All internal references have been moved accordingly.

### 1.1.1 - 19/02/2022

* [Bugfix] - #107 improves robustness of removing insertions and hetatms, resolves #98
* [Packaging] - #108 fixes version mismatches in pytorch_geometric in docker install

### 1.1.0 - 19/02/2022

* [Packaging] - #100 adds docker support.
* [Feature] - #96 Adds support for extracting subgraphs
* [Packaging] - #101 adds support for devcontainers for remote development.
* [Bugfixes] - #95 adds improved robustness for edge construction functions in certain edge cases. Insertions in the PDB were occasionally not picked up due to a brittle implementations. Resolves #74 and #98

### 1.0.11 - 01/02/2022

* [Improvement] - #79 Replaces `Literal` references with `typing_extensions.Literal` for Python 3.7 support.

#### 1.0.10 - 23/12/2021

* [Bug] Adds a fix for #74. Adding a disulfide bond to a protein with no disulphide bonds would fail. This was fixed by adding a check for the presence of a minimum of two CYS residues.
