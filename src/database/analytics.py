"""Compute PageRank and Leiden communities using Neo4j Graph Data Science."""
import argparse
import logging

from neo4j.exceptions import Neo4jError

from src.database.neo4j_client import Neo4jClient

logger = logging.getLogger(__name__)

_DIRECTED = "cit"
_UNDIRECTED = "cit_undirected"


def _project(client: Neo4jClient, graph_name: str, orientation: str) -> None:
    client.run_write(
        f"""
        CALL gds.graph.project(
            $graph_name,
            'Paper',
            {{CITES: {{orientation: '{orientation}'}}}}
        )
        YIELD graphName
        RETURN graphName
        """,
        graph_name=graph_name,
    )


def _drop_projections(client: Neo4jClient) -> None:
    """Free the in-memory projections; a failure here is logged, never raised."""
    for graph_name in (_UNDIRECTED, _DIRECTED):
        try:
            client.run_write(
                """
                CALL gds.graph.drop($graph_name, false)
                YIELD graphName
                RETURN graphName
                """,
                graph_name=graph_name,
            )
        except Neo4jError as error:
            logger.warning("Could not drop GDS projection %s: %s", graph_name, error)


def compute_analytics(client: Neo4jClient) -> None:
    """Write PageRank and Leiden community properties for the citation graph."""
    try:
        _project(client, _DIRECTED, "NATURAL")
        client.run_write(
            """
            CALL gds.pageRank.write($graph_name, {writeProperty: 'pagerank'})
            YIELD nodePropertiesWritten
            RETURN nodePropertiesWritten
            """,
            graph_name=_DIRECTED,
        )
        _project(client, _UNDIRECTED, "UNDIRECTED")
        client.run_write(
            """
            CALL gds.leiden.write($graph_name, {writeProperty: 'community'})
            YIELD communityCount
            RETURN communityCount
            """,
            graph_name=_UNDIRECTED,
        )
    except Neo4jError as error:
        raise RuntimeError(
            "Neo4j Graph Data Science analytics failed. Ensure the "
            "'graph-data-science' plugin is installed and available."
        ) from error
    finally:
        _drop_projections(client)
    logger.info("Computed PageRank and Leiden communities.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    argparse.ArgumentParser(description="Compute Neo4j graph analytics").parse_args()
    with Neo4jClient() as client:
        compute_analytics(client)