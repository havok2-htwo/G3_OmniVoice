import "./g3-base.css";
import "./perf.css";
import "./served-models.css";
import "./styles/app.css";

import React from "react";
import ReactDOM from "react-dom/client";

import { AdminApp } from "./admin/AdminApp";

ReactDOM.createRoot(document.getElementById("root") as HTMLElement).render(
  <React.StrictMode>
    <AdminApp />
  </React.StrictMode>,
);
