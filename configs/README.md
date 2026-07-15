# Configuration files

The five JSON files describe the datasets used by the CSSE paper. They are
metadata and data-layout contracts, not hidden machine-specific paths. Put the
actual root in a command-line argument or in a local copy of a config.

Each dataset file also contains the default CSSE model fields. Grass uses
`top_k=4`, matching the experiment protocol; the other four datasets use
`top_k=3`. Dataset-specific class counts and crop sizes are kept separate so
changing from ISPRS to LoveDA cannot silently reuse the wrong label mapping.
