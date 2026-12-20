// Package tracker provides helpers that correlate execution records across the
// Langfuse and MLflow observability planes.
package tracker

import (
	"net/url"
	"strings"
)

// Tag key constants used to standardize cross-reference metadata attached to
// tracked records.
//
// Pre-conditions: None; these are compile-time constants intended solely as map
// keys and must never be reassigned by callers.
//
// Post-conditions: Each constant holds the exact dotted key string below, so
// consumers can build and read tag maps without re-speculating on spelling.
const (
	// TagLangfuseTraceID keys the Langfuse trace identifier.
	//
	// Pre-conditions: None.
	//
	// Post-conditions: Equals "langfuse.trace_id".
	TagLangfuseTraceID = "langfuse.trace_id"

	// TagLangfuseTraceURL keys the absolute URL of a Langfuse trace.
	//
	// Pre-conditions: None.
	//
	// Post-conditions: Equals "langfuse.trace_url".
	TagLangfuseTraceURL = "langfuse.trace_url"

	// TagMLflowRunID keys the MLflow run identifier.
	//
	// Pre-conditions: None.
	//
	// Post-conditions: Equals "mlflow.run_id".
	TagMLflowRunID = "mlflow.run_id"

	// TagMLflowRunURL keys the absolute URL of an MLflow run.
	//
	// Pre-conditions: None.
	//
	// Post-conditions: Equals "mlflow.run_url".
	TagMLflowRunURL = "mlflow.run_url"
)

// DualPlaneLinks builds the standardized cross-reference tags that link a
// single execution record to its Langfuse trace and its MLflow run.
//
// Pre-conditions: Any parameter may be empty or surrounded by whitespace; base
// URLs may carry trailing slashes.
//
// Post-conditions: Returns a non-nil map[string]string containing standardized
// cross-reference tags: 'langfuse.trace_id' when traceID is non-empty,
// 'langfuse.trace_url' (<langfuseBaseURL>/trace/<escapedTraceID>) when both
// langfuseBaseURL and traceID are non-empty, 'mlflow.run_id' when mlflowRunID
// is non-empty, and 'mlflow.run_url'
// (<mlflowBaseURL>/#/experiments/<escapedExperimentID>/runs/<escapedRunID>)
// when mlflowBaseURL, experimentID, and mlflowRunID are all non-empty.
// Identifiers are stored verbatim (trimmed only) under the ID keys and are
// path-escaped under the URL keys; no other keys are ever present.
func DualPlaneLinks(langfuseBaseURL, traceID, mlflowBaseURL, experimentID, mlflowRunID string) map[string]string {
	lfBase := strings.TrimRight(strings.TrimSpace(langfuseBaseURL), "/")
	tid := strings.TrimSpace(traceID)
	mfBase := strings.TrimRight(strings.TrimSpace(mlflowBaseURL), "/")
	expID := strings.TrimSpace(experimentID)
	runID := strings.TrimSpace(mlflowRunID)

	links := make(map[string]string, 4)

	if tid != "" {
		links[TagLangfuseTraceID] = tid
		if lfBase != "" {
			links[TagLangfuseTraceURL] = lfBase + "/trace/" + url.PathEscape(tid)
		}
	}

	if runID != "" {
		links[TagMLflowRunID] = runID
		if mfBase != "" && expID != "" {
			links[TagMLflowRunURL] = mfBase + "/#/experiments/" + url.PathEscape(expID) + "/runs/" + url.PathEscape(runID)
		}
	}

	return links
}
