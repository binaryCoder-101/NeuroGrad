import cytoscape from "cytoscape";
import dagre from "cytoscape-dagre";

// Register the layout once for the whole app.
cytoscape.use(dagre);

export default cytoscape;
