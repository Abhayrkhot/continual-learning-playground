import { useMutation } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router";
import { postForm, type TraceUploadReport } from "../api/client";
import { ErrorBox } from "../components/ui";

const EXAMPLE = `{"sample_id": "bfcl-simple_0", "messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": null, "tool_calls": [{"function": {"name": "calculate_triangle_area", "arguments": "{\\"base\\": 10, \\"height\\": 5}"}}]}]}`;

export function UploadPage() {
  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState("");
  const [label, setLabel] = useState("");
  const [over, setOver] = useState(false);
  const upload = useMutation({
    mutationFn: async () => {
      const form = new FormData();
      form.append("file", file as File);
      form.append("name", name || (file?.name ?? "upload"));
      if (label) form.append("model_label", label);
      return postForm<TraceUploadReport>("/api/traces", form);
    },
  });
  const rep = upload.data;
  return (
    <>
      <div className="page-head">
        <h2>Upload agent traces</h2>
      </div>
      <div className="panel">
        <p className="muted" style={{ marginTop: 0 }}>
          JSONL or JSONL.gz, one trace per line, each naming the dataset sample it answers. Accepted
          shapes: our trace format (<code>sample_id</code> + chat <code>messages</code>), logged
          OpenAI chat exchanges (<code>request</code> / <code>response</code>), and rows of the
          offline evaluator's <code>samples.jsonl.gz</code>. Every line is validated on its own; the
          valid ones are scored with the same scorer as live runs.
        </p>
        <details>
          <summary>Example line</summary>
          <pre>{EXAMPLE}</pre>
        </details>
      </div>
      <form
        className="panel"
        onSubmit={(e) => {
          e.preventDefault();
          if (file) upload.mutate();
        }}
      >
        <label
          className={`dropzone ${over ? "over" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setOver(true);
          }}
          onDragLeave={() => setOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setOver(false);
            const f = e.dataTransfer.files[0];
            if (f) setFile(f);
          }}
          style={{ display: "block", cursor: "pointer" }}
        >
          <input
            type="file"
            accept=".jsonl,.gz,.json"
            style={{ display: "none" }}
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
            data-testid="file-input"
          />
          {file ? (
            <strong>
              {file.name} ({(file.size / 1024).toFixed(0)} KB)
            </strong>
          ) : (
            "Drop a file here or click to choose"
          )}
        </label>
        <div className="form" style={{ marginTop: 12 }}>
          <label htmlFor="up-name">Run name</label>
          <input
            id="up-name"
            value={name}
            placeholder={file?.name ?? ""}
            onChange={(e) => setName(e.target.value)}
          />
          <label htmlFor="up-label">Model label</label>
          <input id="up-label" value={label} onChange={(e) => setLabel(e.target.value)} />
          <span />
          <div>
            <button className="primary" type="submit" disabled={!file || upload.isPending}>
              {upload.isPending ? "Uploading…" : "Upload and score"}
            </button>
          </div>
        </div>
      </form>
      <ErrorBox error={upload.error} />
      {rep ? (
        <div className="panel" data-testid="upload-report">
          <h3>
            {rep.accepted.toLocaleString()} accepted, {rep.rejected.toLocaleString()} rejected
          </h3>
          <p>
            Formats:{" "}
            {Object.entries(rep.formats)
              .map(([k, v]) => `${k} ${v}`)
              .join(", ") || "none"}
            {rep.run_id ? (
              <>
                {" "}
                · <Link to={`/runs/${rep.run_id}`}>open the scoring run</Link>
              </>
            ) : null}
          </p>
          {rep.errors.length ? (
            <table className="simple">
              <thead>
                <tr>
                  <th style={{ width: 80 }}>Line</th>
                  <th>Problem</th>
                </tr>
              </thead>
              <tbody>
                {rep.errors.map((e) => (
                  <tr key={String(e.line)}>
                    <td>{String(e.line)}</td>
                    <td>{String(e.error)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : null}
        </div>
      ) : null}
    </>
  );
}
